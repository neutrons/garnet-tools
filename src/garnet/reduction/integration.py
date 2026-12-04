import os
import re
import sys
import gc
import subprocess
import traceback
import numpy as np

from mantid.simpleapi import mtd
from mantid import config

config["Q.convention"] = "Crystallography"

config["MultiThreaded.MaxCores"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["TBB_THREAD_ENABLED"] = "0"

from garnet.plots.peaks import PeakPlot, ScanPlot, RadialProfilePlot
from garnet.config.instruments import beamlines
from garnet.reduction.ub import (
    UBModel,
    Optimization,
    Reorient,
    lattice_group,
    write_ub_info,
)
from garnet.reduction.peaks import PeaksModel, PeakModel, centering_reflection
from garnet.reduction.ellipsoid import PeakEllipsoid
from garnet.reduction.resolution import (
    ResolutionEllipsoid,
    PeakShapePlot,
    _CONTAINMENT_SCALE_3D,
)
from garnet.reduction.data import DataModel
from garnet.reduction.projection import PeakProjection

# with a structure in the plan, the percentiles of the log squared
# structure factors between which a reflection's ellipsoid fit prior is
# loosened from _MIN_PRIOR_SCALE (weak) to its full widths (strong)
_F2_PERCENTILES = (25, 90)
_MIN_PRIOR_SCALE = 0.25

# a fitted shape further than this from its prior (chi-squared, 6 degrees
# of freedom, at 99.7%) is taken to be consumed by contamination, and the
# peak discarded
_CONSUMED_SHAPE_CHI2 = 19.80

# a fit whose Gaussian mass outside the measured voxels exceeds its prior's
# by more than this fraction grew or moved out of the data, its size set by
# whatever lies at the edge (e.g. a powder line), and the peak is discarded
_MAX_SUPPORT_LOSS = 0.15

# isotropic displacement parameter of sites given without one (A^2)
_DEFAULT_UISO = 0.005

INTEGRATION = os.path.abspath(__file__)
directory = os.path.dirname(INTEGRATION)

filename = os.path.join(directory, "../utilities/structure.py")
REFLECTIONS = os.path.abspath(filename)

assert os.path.exists(REFLECTIONS)


class Integration(PeakProjection):
    def __init__(self, plan):
        super(Integration, self).__init__(plan)

        self.params = plan["Integration"]
        self.output = plan["OutputName"] + "_integration"

        # each fitted reflection's shape relative to its prior, by peak

        self.validate_params()

    def validate_params(self):
        self.check(
            self.params["Cell"], "in", lattice_group.keys(), "Invalid Cell"
        )
        self.check(
            self.params["Centering"],
            "in",
            centering_reflection.keys(),
            "Invalid Centering",
        )
        self.check(self.params["MinD"], ">", 0, "Invalid minimum d-spacing")
        self.check(self.params["Radius"], ">", 0, "Invalid radius")

        for key in ("ModVec1", "ModVec2", "ModVec3"):
            if self.params.get(key) is None:
                self.params[key] = [0, 0, 0]
            self.check(
                len(self.params[key]), "==", 3, f"{key} must have 3 components"
            )

        if self.params.get("MaxOrder") is None:
            self.params["MaxOrder"] = 0
        if self.params.get("CrossTerms") is None:
            self.params["CrossTerms"] = False
        if self.params.get("OptimizeUB") is None:
            self.params["OptimizeUB"] = False
        if self.params.get("OptimizePeaks") is None:
            self.params["OptimizePeaks"] = False
        if self.params.get("ProfileFit") is None:
            self.params["ProfileFit"] = True

        self.check(
            self.params["MaxOrder"], ">=", 0, "MaxOrder must be non-negative"
        )
        self.check(
            type(self.params["CrossTerms"]),
            "is",
            bool,
            "CrossTerms must be a boolean",
        )
        self.check(
            type(self.params["ProfileFit"]),
            "is",
            bool,
            "ProfileFit must be a boolean",
        )

    @staticmethod
    def integrate_parallel(plan, runs, proc):
        plan["Runs"] = runs
        plan["ProcName"] = "_p{}".format(proc)

        instance = Integration(plan)
        instance.proc = proc
        instance.n_proc = 1

        return instance.integrate()

    @staticmethod
    def combine_parallel(plan, files):
        instance = Integration(plan)

        return instance.combine(files)

    def combine(self, files):
        output_file = self.get_output_file()
        result_file = self.get_file(output_file, "")

        data = DataModel(beamlines[self.plan["Instrument"]])
        data.update_raw_path(self.plan)

        self.data = data

        self.make_plot = False

        peaks = PeaksModel()

        for file in files:
            peaks.load_peaks(file, "tmp")
            peaks.combine_peaks("tmp", "combine")

        self.write_timing()

        for file in files:
            os.remove(file)

            mat_file = os.path.splitext(file)[0] + ".mat"

            if os.path.exists(mat_file):
                os.remove(mat_file)

        peaks.reset_satellites("combine")

        if data.workspace_exists("combine"):
            peaks.save_peaks(result_file, "combine")

            opt = Optimization("combine")
            opt.optimize_lattice(self.params["Cell"])

            ub_file = os.path.splitext(result_file)[0] + ".mat"

            ub = UBModel("combine")
            ub.save_UB(ub_file)

            self.cleanup()
            self.write(result_file)
        else:
            self.cleanup()

    def write(self, result_file):
        try:
            process = subprocess.Popen(
                [sys.executable, REFLECTIONS, self.plan["YAML"]],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            out, err = process.communicate()
            if process.returncode == 0:
                print("First command succeeded:", out.decode().strip())
            else:
                raise subprocess.SubprocessError(err.decode().strip())
        except (FileNotFoundError, subprocess.SubprocessError):
            subprocess.Popen([sys.executable, REFLECTIONS, self.plan["YAML"]])

    def integrate(self):
        output_file = self.get_output_file()

        data = DataModel(beamlines[self.plan["Instrument"]])
        data.update_raw_path(self.plan)

        peaks = PeaksModel()

        self.make_plot = True

        runs = self.plan["Runs"]

        self.run = 0
        self.runs = len(runs)

        result_file = self.get_file(output_file, "")

        timer = self.timer

        for run in runs:
            self.run += 1

            self.status = "{}: {:}/{:}".format(self.proc, self.run, len(runs))

            timer.set_run(run)

            data.load_data("data", self.plan["IPTS"], run)

            timer.lap("load data")

            data.load_generate_normalization(
                self.plan["VanadiumFile"], self.plan.get("FluxFile")
            )

            timer.lap("load normalization")

            data.apply_calibration(
                "data",
                self.plan.get("DetectorCalibration"),
                self.plan.get("TubeCalibration"),
                self.plan.get("GoniometerCalibration"),
            )

            timer.lap("calibration")

            data.preprocess_detectors("data")

            timer.lap("preprocess detectors")

            data.crop_for_normalization("data")

            timer.lap("crop for normalization")

            data.apply_mask("data", self.plan.get("MaskFile"))

            timer.lap("mask")

            data.load_clear_UB(self.plan["UBFile"], "data", run)

            timer.lap("load UB")

            data.load_background(
                self.plan.get("BackgroundFile"),
                "data",
                self.plan.get("DetectorCalibration"),
                self.plan.get("TubeCalibration"),
                remove=False,
            )

            lamda_min, lamda_max = data.wavelength_band

            timer.lap("load background")

            d_min = self.params["MinD"]

            centering = self.params["Centering"]

            cell = self.params["Cell"]

            self.cntrt = data.get_counting_rate("data")

            # ---

            r_cut = self.params["Radius"]

            data.subtract_background("data")

            timer.lap("subtract background")

            app = "_sub" if data.workspace_exists("data_sub") else ""

            # in quick mode only the optional peak optimization needs MD
            if self.params["ProfileFit"] or self.params["OptimizePeaks"]:
                data.convert_to_Q_sample("data" + app, "md", lorentz_corr=True)

            timer.lap("convert to Q sample")

            self.predict_all_peaks(
                "data" + app,
                "md",
                "peaks",
                centering,
                d_min,
                lamda_min,
                lamda_max,
            )

            peak = PeakModel("peaks")

            self.orig_d = {
                peak.get_hklmnp(i): peak.get_d_from_ub(i)
                for i in range(peak.get_number_peaks())
            }

            timer.lap("predict peaks")

            if self.params["OptimizePeaks"]:
                self.optimize_peaks(
                    "data" + app, "md", "peaks", centering, cell, run
                )

            timer.lap("optimize peaks")

            # md_file = self.get_diagnostic_file("run#{}_data".format(run))
            # data.save_histograms(md_file, "md")

            self.data = data

            div_params = beamlines[self.plan["Instrument"]].get(
                "DivergenceParams"
            )

            self.prior_res = None
            if div_params is not None:
                self.prior_res = ResolutionEllipsoid(
                    "peaks", r_cut=r_cut, mosaic="full"
                )
                self.prior_res.set_variance_parameters_deg(div_params)

            timer.lap("prior resolution model")

            if not self.params["ProfileFit"]:
                self.refine_peak_shapes(
                    peaks, "data", "peaks", self.prior_res, r_cut
                )
            elif self.prior_res is not None:
                peaks.stash_run_number("peaks")

                radii = self.prior_res.renumber_by_size(5)

                peaks.integrate_peaks_with_radii(
                    "md", "peaks", radii, centroid=True, update=True
                )

                peaks.restore_run_number("peaks")
            else:
                peaks.integrate_peaks(
                    "md",
                    "peaks",
                    r_cut / np.cbrt(3),
                    centroid=True,
                    update=True,
                )

            timer.lap("observed peak shapes")

            if self.params["OptimizeUB"]:
                self.optimize_ub("data" + app, "md", "peaks", cell, run)

            timer.lap("optimize UB")

            res = ResolutionEllipsoid("peaks", r_cut=r_cut, mosaic="isotropic")
            fixed_instrumental = (
                self.prior_res.model if self.prior_res is not None else None
            )
            res.fit(fixed_instrumental=fixed_instrumental)

            timer.lap("fit resolution model")

            if res.model is not None:
                res_file = self.get_plot_file("run#{}_res".format(run))
                res.plot_diagnostics(res_file)

                res_csv_file = self.get_plot_file(
                    "run#{}_res".format(run), ext=".csv"
                )
                res.write_diagnostics_csv(res_csv_file)

                self.plot_peak_shape_diagnostics("peaks", res, r_cut, 21)

            timer.lap("resolution diagnostics")

            self.predict_all_peaks(
                "data" + app,
                "md",
                "peaks",
                centering,
                d_min,
                lamda_min,
                lamda_max,
            )

            timer.lap("predict peaks")

            pk_file = self.get_diagnostic_file("run#{}_peaks".format(run))
            peaks.save_peaks(pk_file, "peaks")

            timer.lap("save peaks")

            self.predict_all_peaks(
                "data" + app,
                "md",
                "peaks",
                centering,
                d_min,
                lamda_min,
                lamda_max,
            )

            timer.lap("predict peaks")

            if res.model is not None:
                res.apply()

            data.delete_workspace("md")

            ub = UBModel("peaks")
            self.P = ub.centering_matrix(centering)

            timer.lap("apply resolution model")

            self.peaks, self.data = peaks, data
            self.r_cut = r_cut

            # a diagnostic fit along Q, always made and logged with each
            # peak's 3D integration so that both are kept side by side; the
            # intensities are those of the 3D integration. It is made before
            # the events are masked to each bank
            radial = self.fit_radial_profiles("data", "peaks", res, r_cut)

            if self.params["ProfileFit"]:
                self.prior_scales = self.structure_factor_prior_scales("peaks")

                banks = peaks.get_bank_names("peaks")

                ub = UBModel("peaks")

                ub.copy_UB("data")

                for bank in banks:
                    if self.make_plot:
                        self.peak_plot = PeakPlot()

                    data.mask_to_bank("data", bank)

                    data.preprocess_detector_banks(bank)

                    data.convert_to_Q_sample(bank, bank, False, bank + "_dets")

                    peak_dict = self.extract_peak_info(
                        "peaks", r_cut, bank=bank
                    )

                    data.delete_workspace(bank)

                    data.delete_workspace(bank + "_dets")

                    results = self.integrate_peaks(peak_dict)

                    del peak_dict

                    self.update_peak_info("peaks", results, radial=radial)

                    del results

                    gc.collect()

                    if self.make_plot:
                        self.peak_plot.close()
            else:
                # the count is of the background-subtracted events, if any
                self.integrate_peaks_normalized(
                    "data" + app, "peaks", res, r_cut, radial=radial
                )

            self.write_radial_diagnostics("peaks", radial, run)

            timer.lap("integrate peaks")

            peaks.update_scale_factor("peaks", data.monitor)

            peaks.combine_peaks("peaks", "combine")

            pk_file = self.get_diagnostic_file("run#{}_integrate".format(run))

            peaks.save_peaks(pk_file, "peaks")

            data.delete_workspace("data")

            data.delete_workspace("data_sub")

            data.delete_workspace("peaks")

            timer.lap("save and clean up")

            self.save_timing()

        peaks.remove_weak_peaks("combine", -100)

        peaks.save_peaks(result_file, "combine")

        timer.lap("save result")
        self.save_timing()

        # ---

        mtd.clear()

        return result_file

    def predict_add_satellite_peaks(
        self, peaks_ws, md_ws, lamda_min, lamda_max
    ):
        if self.params["MaxOrder"] > 0:
            sat_min_d = self.params["MinD"]
            if self.params.get("SatMinD") is not None:
                sat_min_d = self.params["SatMinD"]

            peaks = PeaksModel()
            peaks.predict_satellite_peaks(
                peaks_ws,
                md_ws,
                self.params["Centering"],
                lamda_min,
                lamda_max,
                sat_min_d,
                self.params["ModVec1"],
                self.params["ModVec2"],
                self.params["ModVec3"],
                self.params["MaxOrder"],
                self.params["CrossTerms"],
            )

    def predict_all_peaks(
        self, data, md, peaks_ws, centering, d_min, lamda_min, lamda_max
    ):
        peaks = PeaksModel()
        peaks.predict_peaks(
            data, peaks_ws, centering, d_min, lamda_min, lamda_max
        )

        # quick integration makes no MD, so the goniometers are the events'
        gon_ws = md if mtd.doesExist(md) else data
        self.predict_add_satellite_peaks(
            peaks_ws, gon_ws, lamda_min, lamda_max
        )

    def optimize_ub(self, data, md, peaks_ws, cell, run):
        source = peaks_ws
        if not self.params["ProfileFit"]:
            # Only the peaks whose centers were refined: the others are
            # still at the positions predicted from the current UB, which
            # carry no information and would only pull it back.
            source = peaks_ws + "_refined"
            PeaksModel().copy_shaped_peaks(peaks_ws, source)

        opt = Optimization(source, tol=0.15)
        opt.optimize_lattice(cell)

        ub_file = self.get_diagnostic_file("run#{}_ub".format(run))
        ub_file = os.path.splitext(ub_file)[0] + ".mat"

        ub = UBModel(source)
        ub.save_UB(ub_file)

        info_file = self.get_diagnostic_file("run#{}_ub".format(run), ".txt")
        write_ub_info(info_file, run, self.params["MinD"], opt, ub)

        if source != peaks_ws:
            ub.copy_UB(peaks_ws)
        ub.copy_UB(data)
        if mtd.doesExist(md):
            ub.copy_UB(md)

        if source != peaks_ws:
            mtd.remove(source)

    def optimize_peaks(
        self, data, md, peaks_ws, centering, cell, run, reindex=False, tol=0.15
    ):
        ub = UBModel(peaks_ws)

        peaks = PeaksModel()

        UB = ub.get_UB()

        min_d, max_d = ub.get_primitive_cell_length_range(centering)

        Q_min, _ = ub.shortest_reciprocal_spacing(centering)

        result = peaks.scan_threshold(md, peaks_ws, Q_min)

        scan_file = self.get_plot_file("run#{}_scan".format(run))

        scan_plot = ScanPlot(*result)
        scan_plot.save_plot(scan_file)

        peaks.remove_duplicate_peaks(peaks_ws)

        ub = UBModel(peaks_ws)

        if reindex:
            ub.determine_UB_with_primitive_cell(min_d, max_d, tol=tol)

            ub.select_type(cell, centering, tol)

            ub.index_peaks(tol)

            ub.refine_UB_with_constraints(cell, tol)

            Reorient(peaks_ws, UB, cell)

            ub.copy_UB(data)
            ub.copy_UB(md)

        ub_file = self.get_diagnostic_file("run#{}_ub".format(run))
        ub_file = os.path.splitext(ub_file)[0] + ".mat"

        ub.save_UB(ub_file)

    def get_file(self, file, ws=""):
        """
        Update filename with identifier name and optional workspace name.

        Parameters
        ----------
        file : str
            Original file name.
        ws : str, optional
            Name of workspace. The default is ''.

        Returns
        -------
        output_file : str
            File with updated name for identifier and workspace name.

        """

        if len(ws) > 0:
            ws = "_" + ws

        return self.append_name(file).replace(".nxs", ws + ".nxs")

    def append_name(self, file):
        """
        Update filename with identifier name.

        Parameters
        ----------
        file : str
            Original file name.

        Returns
        -------
        output_file : str
            File with updated name for identifier name.

        """

        append = (
            self.cell_centering_name()
            + self.modulation_name()
            + self.resolution_name()
        )

        name, ext = os.path.splitext(file)

        return name + append + ext

    def cell_centering_name(self):
        """
        Lattice and reflection condition.

        Returns
        -------
        lat_ref : str
            Underscore separated strings.

        """

        cell = self.params["Cell"]
        centering = self.params["Centering"]

        return "_" + cell + "_" + centering

    def modulation_name(self):
        """
        Modulation vectors.

        Returns
        -------
        mod : str
            Underscore separated vectors and max order

        """

        mod = ""

        max_order = self.params.get("MaxOrder")
        mod_vec_1 = self.params.get("ModVec1")
        mod_vec_2 = self.params.get("ModVec2")
        mod_vec_3 = self.params.get("ModVec3")
        cross_terms = self.params.get("CrossTerms")

        if max_order > 0:
            for vec in [mod_vec_1, mod_vec_2, mod_vec_3]:
                if np.linalg.norm(vec) > 0:
                    mod += "_({},{},{})".format(*vec)
            if cross_terms:
                mod += "_mix"

        return mod

    def resolution_name(self):
        """
        Minimum d-spacing and starting radii

        Returns
        -------
        res_rad : str
            Underscore separated strings.

        """

        min_d = self.params["MinD"]
        max_r = self.params["Radius"]

        return "_d(min)={:.2f}".format(min_d) + "_r(max)={:.2f}".format(max_r)

    def unit_key(self, v, tol=1e-2):
        v = np.asarray(v)
        v = v / np.linalg.norm(v)
        return tuple(np.round(v / tol).astype(int).tolist())

    def integrate_peaks(self, data):
        result = {}

        for key, value in data.items():
            data_info, peak_info, index = value

            (
                Q0,
                Q1,
                Q2,
                d,
                n,
                dQ,
                shape,
                projections,
                c,
                neighbors,
                b,
                m,
                sigma_c,
                prior_scale,
            ) = data_info

            (
                peak_file,
                hkl,
                d_spacing,
                wavelength,
                angles,
                goniometer,
            ) = peak_info

            print(self.status + " 2/2 {:}/{:}".format(index, self.total))

            weights = self.voxel_weights(Q0, Q1, Q2, c, neighbors)

            ellipsoid = PeakEllipsoid()
            ellipsoid.update_constraints(Q0, Q1, Q2, dQ)
            ellipsoid.update_estimate(shape, sigma_c, prior_scale)

            args = (Q0, Q1, Q2, d, n, dQ, c, weights)
            fit_params = ellipsoid.fit(*args, b=b, m=m)

            intens_params = None
            if fit_params is not None:
                # a shape far beyond its prior, e.g. grown over
                # contamination, is not the peak's
                distance = ellipsoid.shape_prior_distance()
                if distance > _CONSUMED_SHAPE_CHI2:
                    result[key] = None
                    message = "Discarding {}: shape {:.1f} from prior"
                    print(message.format(hkl, distance))
                    del ellipsoid
                    continue

                intens_params = ellipsoid.extract_result(*fit_params, c)

                if intens_params is None:
                    result[key] = None
                    print("Cannot extract fit")
                    del ellipsoid
                    continue

                loss = ellipsoid.support_loss()
                if loss > _MAX_SUPPORT_LOSS:
                    result[key] = None
                    message = "Discarding {}: {:.0%} of fit outside data"
                    print(message.format(hkl, loss))
                    del ellipsoid
                    continue

                c, S, *best_fit = ellipsoid.best_fit

                shape = self.revert_ellipsoid_parameters(
                    intens_params, projections
                )

                norm_params = Q0, Q1, Q2, d, n, c, S

                try:
                    intens, sig = ellipsoid.integrate(*norm_params, b=b, m=m)
                except Exception as e:
                    print("Exception extracting intensity: {}".format(e))
                    print(traceback.format_exc())
                    result[key] = None

                info = ellipsoid.info
                best_prof = ellipsoid.best_prof
                best_proj = ellipsoid.best_proj
                data_norm_fit = ellipsoid.data_norm_fit
                reddev = ellipsoid.reddev
                intensity = ellipsoid.intensity
                sigma = ellipsoid.sigma
                peak_background_mask = ellipsoid.peak_background_mask
                profile_iterations = ellipsoid.profile_iterations
                estimated_fit = ellipsoid.estimated_fit
                bkg_prof = ellipsoid.best_bkg_prof

                if self.make_plot:
                    self.peak_plot.add_ellipsoid_fit(best_fit)

                    self.peak_plot.add_profile_fit(best_prof)

                    self.peak_plot.add_profile_bkg(bkg_prof)

                    self.peak_plot.add_projection_fit(best_proj)

                    self.peak_plot.add_ellipsoid(c, S)

                    self.peak_plot.add_estimated_ellipsoid(*estimated_fit)

                    self.peak_plot.update_envelope(*peak_background_mask)

                    self.peak_plot.add_peak_info(
                        hkl, d_spacing, wavelength, angles, goniometer
                    )

                    self.peak_plot.add_peak_stats(reddev, intensity, sigma)

                    self.peak_plot.add_data_norm_fit(*data_norm_fit)

                    self.peak_plot.add_profile_iterations(profile_iterations)

                    try:
                        self.peak_plot.save_plot(peak_file)
                    except Exception as e:
                        print("Exception saving figure: {}".format(e))
                        print(traceback.format_exc())

                result[key] = intens, sig, shape, info, hkl

            del ellipsoid

        return result

    def pad_to_shape(self, x, shape, fill=0):
        out = np.full(shape, fill, dtype=np.result_type(x, fill))
        sx, sy, sz = x.shape
        out[:sx, :sy, :sz] = x
        return out

    def add_with_padding(self, a, b, fill=0):
        a = np.asarray(a)
        b = np.asarray(b)
        if a.ndim != 3 or b.ndim != 3:
            raise ValueError("Both arrays must be 3D")

        shape = tuple(max(sa, sb) for sa, sb in zip(a.shape, b.shape))
        a2 = self.pad_to_shape(a, shape, fill=fill)
        b2 = self.pad_to_shape(b, shape, fill=fill)
        return a2 + b2

    def extract_peak_info(
        self, peaks_ws, r_cut, norm=False, fit=True, bank=None
    ):
        """
        Obtain peak information for envelope determination.

        Parameters
        ----------
        peaks_ws : str
            Peaks table.
        r_cut : list or float
            Cutoff radius parameter(s).

        """

        data = self.data

        peak = PeakModel(peaks_ws)

        n_peak = peak.get_number_peaks()

        UB = peak.get_UB()

        ub = UBModel(peaks_ws)

        peak_dict = {}

        indices = range(n_peak)

        if bank is not None:
            inds = []
            for i in indices:
                if peak.get_bank_name(i) == bank:
                    inds.append(i)
            indices = inds

        self.total = len(indices)
        self.bank = bank

        hkls = []
        for i in indices:
            hkls.append(peak.get_hkl(i))

        for j, i in enumerate(indices):
            print(
                self.status
                + " 1/2  #{:}: {:}/{:}".format(self.bank, j, self.total)
            )

            d_spacing = peak.get_d_spacing(i)

            hkl = peak.get_hkl(i)

            sigma_c = ub.get_center_uncertainty(hkl)

            prior_scales = getattr(self, "prior_scales", None)
            prior_scale = 1.0 if prior_scales is None else prior_scales[i]

            lamda = peak.get_wavelength(i)

            angles = peak.get_angles(i)

            two_theta, az_phi = angles

            peak.set_peak_intensity(i, 0, 0)

            goniometer = peak.get_goniometer_angles(i)

            orig_d = self.orig_d.get(peak.get_hklmnp(i))

            peak_name = peak.get_peak_name(i, d=orig_d)

            dQ = data.get_resolution_in_Q(lamda, two_theta)

            R = peak.get_goniometer_matrix(i)

            bank_name = peak.get_bank_name(i)

            shape = peak.get_peak_shape(i)

            bin_params = UB, hkl, lamda, R, two_theta, az_phi, shape, dQ

            bin_extent = self.bin_extent(*bin_params)

            bins, extents, projections, transform, conversion = bin_extent

            center = conversion @ hkl

            neighbors = [
                conversion @ hkl for k, hkl in enumerate(hkls) if k != j
            ]

            data.normalize_to_hkl(bank_name, transform, extents, bins)

            d, _, Q0, Q1, Q2 = data.extract_bin_info(bank_name + "_data")
            n, _, Q0, Q1, Q2 = data.extract_bin_info(bank_name + "_norm")

            b, m = None, None
            if data.workspace_exists(bank_name + "_bkg_data"):
                b, *_ = data.extract_bin_info(bank_name + "_bkg_data")
                m, *_ = data.extract_bin_info(bank_name + "_bkg_norm")

            data.check_volume_preservation(bank_name + "_result")

            peak_file = self.get_diagnostic_file(peak_name)

            directory = os.path.dirname(peak_file)

            os.makedirs(directory, exist_ok=True)

            data_file = self.get_diagnostic_file(peak_name + "_data")
            norm_file = self.get_diagnostic_file(peak_name + "_norm")

            data.save_histograms(data_file, bank_name + "_data")
            data.save_histograms(norm_file, bank_name + "_norm")

            data.clear_norm(bank_name)

            params = self.project_ellipsoid_parameters(shape, projections)

            data_info = (
                Q0,
                Q1,
                Q2,
                d,
                n,
                dQ,
                params,
                projections,
                center,
                neighbors,
                b,
                m,
                sigma_c,
                prior_scale,
            )

            peak_file = self.get_plot_file(peak_name)

            directory = os.path.dirname(peak_file)

            os.makedirs(directory, exist_ok=True)

            peak_info = (peak_file, hkl, d_spacing, lamda, angles, goniometer)

            peak_dict[i] = data_info, peak_info, j

        return peak_dict

    def update_peak_offsets(self, peaks_ws, offsets, peak_dict):
        peak = PeakModel(peaks_ws)

        c0, c1, c2, Q = offsets

        for i, value in peak_dict.items():
            if value is not None:
                data_info, peak_info = peak_dict[i]

                projections = data_info[7]

                W = np.column_stack(projections)

                vec = [c0[i] + Q[i], c1[i], c2[i]]

                if np.isfinite(vec).all():
                    Q0, Q1, Q2 = np.dot(W, vec)

                    peak.set_peak_center(i, Q0, Q1, Q2)

    def update_peak_info(self, peaks_ws, peak_dict, radial=None):
        peak = PeakModel(peaks_ws)

        for i, value in peak_dict.items():
            if value is not None:
                I, sigma, shape, info, hkl = value

                peak.set_peak_intensity(i, I, sigma)

                peak.set_peak_shape(i, *shape)

                Qx, Qy, Qz = shape[:3]
                info["Qx"] = Qx
                info["Qy"] = Qy
                info["Qz"] = Qz
                info["cntrt"] = self.cntrt

                if radial is not None:
                    info.update(self.radial_info(radial[i]))

                peak.add_diagnostic_info(i, info)

            else:
                peak.set_peak_intensity(i, 0, 0)

    def model_ellipsoids(self, peaks_ws, res, r_cut):
        """
        Each peak's ellipsoid from a resolution model, as containment radii
        and Q-lab principal axes (columns), within the region; spheres
        filling the region if there is no model.

        Parameters
        ----------
        peaks_ws : str
            Name of peaks table.
        res : ResolutionEllipsoid or None
            Resolution model.
        r_cut : float
            Radius of the region around each peak, which bounds the
            background shell.

        Returns
        -------
        radii : list
            Containment radii of each peak.
        directions : list
            Principal axes (columns) of each peak in Q-lab.

        """

        r_max = r_cut / np.cbrt(3)

        radii, directions = [], []
        for i in range(mtd[peaks_ws].getNumberPeaks()):
            if res is not None and res.model is not None:
                # S = V diag(r^2) V^T, in Q-lab
                r2, V = np.linalg.eigh(res.predict_lab_S(i))
                r = np.sqrt(np.clip(r2, 0, None))
            else:
                r, V = np.full(3, r_max), np.eye(3)
            radii.append(np.clip(r, 1e-3 * r_max, r_max))
            directions.append(V)

        return radii, directions

    def refine_peak_shapes(self, peaks, data_ws, peaks_ws, prior_res, r_cut):
        """
        Observed peak shapes for the resolution model, without binning:
        starting from each peak's prior ellipsoid, the center and shape of
        every strong enough peak are refined by a profile fit normalized by
        flux and solid angle, so they are those of the intensity rather than
        of the counts. A refined peak is moved to its fitted center and given
        its fitted ellipsoid (as containment radii, in the sample frame); the
        others are left without a shape, so the resolution model ignores
        them.

        Parameters
        ----------
        peaks : PeaksModel
            Peaks model to integrate with.
        data_ws : str
            Name of the events, cropped for normalization.
        peaks_ws : str
            Name of peaks table.
        prior_res : ResolutionEllipsoid or None
            Prior resolution model, from the instrument configuration.
        r_cut : float
            Radius of the region around each peak.

        With a structure in the plan's Material, each peak's squared
        structure factor is its input intensity, from which
        IntegratePeaksShapeMD expects how strong it is: only the shapes of
        peaks expected to be strong enough are refined, so that a peak
        expected to be weak, e.g. one made to look strong by contamination
        from the sample environment, does not shape the resolution model.
        The intensities are not affected.

        """

        # containment radius of a standard deviation
        scale = np.sqrt(_CONTAINMENT_SCALE_3D)

        with self.timer.section("prior ellipsoids"):
            radii, directions = self.model_ellipsoids(
                peaks_ws, prior_res, r_cut
            )

        # without a structure, no input intensities, so no expectation
        F2 = self.expected_structure_factors(peaks_ws)
        peak = PeakModel(peaks_ws)
        ws = mtd[peaks_ws]
        for i in range(ws.getNumberPeaks()):
            ws.getPeak(i).setIntensity(0.0 if F2 is None else F2[i])
            ws.getPeak(i).setSigmaIntensity(0.0)

        with self.timer.section("IntegratePeaksShapeMD refining shapes"):
            diagnostics = peaks.integrate_peaks_normalized(
                data_ws,
                peaks_ws,
                [r / scale for r in radii],
                directions,
                r_cut,
                profile_fit=True,
                adjust_center=True,
                adjust_shape=True,
                # the predicted positions are off by the calibration's
                # errors, which can be several standard deviations along a
                # peak's narrow axis
                max_center_shift=4.0,
            )

            if diagnostics is not None:
                refined = [d for d in diagnostics if d["shape_adjusted"]]
                kept = [d for d in diagnostics if not d["shape_adjusted"]]
                self.timer.add(
                    "fits refining shapes",
                    sum(d["fit_seconds"] for d in refined),
                    len(refined),
                )
                self.timer.add(
                    "fits keeping stored shapes",
                    sum(d["fit_seconds"] for d in kept),
                    len(kept),
                )

        # with AdjustShape, IntegratePeaksShapeMD moves only the centers of
        # the peaks whose shapes it refines; the rest are fitted again with
        # their prior shapes held, so that their centers alone are refined
        # (by at most their smallest standard deviation)
        offsets = {}
        if diagnostics is not None:
            kept = [
                i
                for i in range(ws.getNumberPeaks())
                if not diagnostics[i]["shape_adjusted"]
            ]
            if kept:
                with self.timer.section("IntegratePeaksShapeMD centers"):
                    offsets = self.refine_peak_centers(
                        peaks,
                        data_ws,
                        peaks_ws,
                        kept,
                        radii,
                        directions,
                        r_cut,
                        scale,
                    )

        n_refined = n_recentered = 0
        for i in range(ws.getNumberPeaks()):
            if diagnostics is None:
                peak.clear_peak_shape(i)
                continue

            diag = diagnostics[i]
            R = ws.getPeak(i).getGoniometerMatrix()

            if not diag["shape_adjusted"]:
                peak.clear_peak_shape(i)
                offset = offsets.get(i)
                if offset is not None:
                    Q = np.array(ws.getPeak(i).getQLabFrame()) + offset
                    c0, c1, c2 = R.T @ Q
                    if peak.set_peak_center(i, c0, c1, c2):
                        n_recentered += 1
                continue

            Q = np.array(ws.getPeak(i).getQLabFrame()) + diag["offset"]
            c0, c1, c2 = R.T @ Q
            r0, r1, r2 = diag["sigmas"] * scale
            v0, v1, v2 = (R.T @ diag["directions"]).T.tolist()

            peak.set_peak_shape(i, c0, c1, c2, r0, r1, r2, v0, v1, v2)
            n_refined += 1

        print(
            "refined {} peak shapes, re-centered {} more peaks".format(
                n_refined, n_recentered
            )
        )

    def refine_peak_centers(
        self,
        peaks,
        data_ws,
        peaks_ws,
        indices,
        radii,
        directions,
        r_cut,
        scale,
    ):
        """
        Refine the centers of some peaks with their shapes held, on a copy
        of the peaks table.

        Parameters
        ----------
        peaks : PeaksModel
            Peaks model, to integrate with.
        data_ws : str
            Name of the event workspace.
        peaks_ws : str
            Name of peaks table.
        indices : list of int
            Peaks to re-center.
        radii, directions : list
            Each peak's (all peaks') prior ellipsoid, as from
            `model_ellipsoids`.
        r_cut : float
            Radius of the region around each peak.
        scale : float
            Containment radius of a standard deviation.

        Returns
        -------
        offsets : dict
            Center offset (Q-lab) of each peak index whose fit found a
            finite, nonzero one.

        """

        from mantid.simpleapi import (
            CloneWorkspace,
            DeleteTableRows,
            DeleteWorkspace,
        )

        subset = peaks_ws + "_centers"
        CloneWorkspace(InputWorkspace=peaks_ws, OutputWorkspace=subset)
        drop = sorted(
            set(range(mtd[peaks_ws].getNumberPeaks())) - set(indices)
        )
        if drop:
            DeleteTableRows(TableWorkspace=subset, Rows=drop)

        diagnostics = peaks.integrate_peaks_normalized(
            data_ws,
            subset,
            [radii[i] / scale for i in indices],
            [directions[i] for i in indices],
            r_cut,
            profile_fit=True,
            adjust_center=True,
            adjust_shape=False,
        )

        offsets = {}
        if diagnostics is not None:
            for i, diag in zip(indices, diagnostics):
                offset = np.asarray(diag["offset"], dtype=float)
                if np.all(np.isfinite(offset)) and np.any(offset != 0):
                    offsets[i] = offset

        if mtd.doesExist(subset):
            DeleteWorkspace(Workspace=subset)

        return offsets

    def expected_structure_factors(self, peaks_ws):
        """
        Each peak's squared structure factor, from the structure in the
        plan's Material (SpaceGroup and Sites, with TwinLaws if any, the
        twin domains weighted equally) and the peaks' lattice. Satellites,
        whose modulation is not known, and unindexed peaks are taken as
        absent.

        Parameters
        ----------
        peaks_ws : str
            Name of peaks table.

        Returns
        -------
        F2 : ndarray or None
            Squared structure factor of each peak; None if the plan has no
            structure.

        """

        material = self.plan.get("Material") or {}
        space_group, sites = material.get("SpaceGroup"), material.get("Sites")
        if not space_group or not sites:
            return None

        from mantid.geometry import CrystalStructure, ReflectionGenerator
        from mantid.kernel import V3D
        from garnet.reduction.crystallography import space_groups

        ws = mtd[peaks_ws]
        ol = ws.sample().getOrientedLattice()
        cell = " ".join(
            str(v)
            for v in (
                ol.a(),
                ol.b(),
                ol.c(),
                ol.alpha(),
                ol.beta(),
                ol.gamma(),
            )
        )

        scatterers = []
        for site in sites:
            atom = str(site[0])
            # a site label such as Si1 to its element; isotopes as (Li7)
            if not atom.startswith("("):
                match = re.match(r"[A-Z][a-z]?", atom)
                atom = match.group(0) if match else atom
            x, y, z = (float(v) for v in site[1:4])
            occ = float(site[4]) if len(site) > 4 else 1.0
            u_iso = float(site[5]) if len(site) > 5 else _DEFAULT_UISO
            scatterers.append(
                "{} {} {} {} {} {}".format(atom, x, y, z, occ, u_iso)
            )

        try:
            symbol = space_groups.get(str(space_group).replace(" ", ""))
            structure = CrystalStructure(
                cell, symbol or space_group, "; ".join(scatterers)
            )
            generator = ReflectionGenerator(structure)
        except (RuntimeError, ValueError) as e:
            print("Structure factors not used: {}".format(e))
            return None

        twins = [np.eye(3)]
        twins += [
            np.array(T, dtype=float) for T in material.get("TwinLaws") or []
        ]

        n_peaks = ws.getNumberPeaks()
        hkls, owners = [], []
        for i in range(n_peaks):
            peak = ws.getPeak(i)
            hkl = np.array(peak.getIntHKL())
            if np.any(np.array(peak.getIntMNP()) != 0) or not hkl.any():
                continue
            # each domain contributes the reflection it puts at this peak
            for T in twins:
                h = T @ hkl
                if np.allclose(h, np.round(h), atol=1e-3):
                    hkls.append(V3D(*np.round(h)))
                    owners.append(i)

        F2 = np.zeros(n_peaks)
        if hkls:
            np.add.at(F2, owners, generator.getFsSquared(hkls))

        return F2 / len(twins)

    def structure_factor_prior_scales(self, peaks_ws):
        """
        Factor scaling the widths of each peak's ellipsoid fit prior, from
        how strong its reflection is expected to be: its log squared
        structure factor, clipped between the _F2_PERCENTILES of the
        reflections with any, maps linearly onto _MIN_PRIOR_SCALE to 1.
        Reflections with none, such as satellites, get _MIN_PRIOR_SCALE.

        Parameters
        ----------
        peaks_ws : str
            Name of peaks table.

        Returns
        -------
        scales : ndarray or None
            Prior scale of each peak; None if the plan has no structure.

        """

        F2 = self.expected_structure_factors(peaks_ws)
        if F2 is None or not np.any(F2 > 0):
            return None

        log_F2 = np.log(F2[F2 > 0])
        low, high = np.percentile(log_F2, _F2_PERCENTILES)

        w = np.zeros_like(F2)
        if high > low:
            w[F2 > 0] = np.clip((log_F2 - low) / (high - low), 0, 1)
        else:
            w[F2 > 0] = 1

        scales = _MIN_PRIOR_SCALE + (1 - _MIN_PRIOR_SCALE) * w

        print(
            "structure factor prior: {} of {} reflections held tightest, "
            "{} loosest".format(np.sum(w == 0), len(w), np.sum(w == 1))
        )

        return scales

    def integrate_peaks_normalized(
        self, data_ws, peaks_ws, res, r_cut, radial=None
    ):
        """
        Quick integration of every peak: the events in its resolution
        ellipsoid less those in the equal-volume shell around it, already
        normalized by flux and solid angle by IntegratePeaksShapeMD.

        Parameters
        ----------
        data_ws : str
            Name of the events, cropped for normalization.
        peaks_ws : str
            Name of peaks table; its peak shapes are left unchanged.
        res : ResolutionEllipsoid
            Resolution model giving each peak's ellipsoid; if it has no
            model, spheres filling the radius are used instead.
        r_cut : float
            Radius of the region around each peak, which bounds the
            background shell.
        radial : list, optional
            Radial fit of each peak from `fit_radial_profiles`, logged with
            its diagnostics (``I_rad``, ``s_rad``, ``rad_cov``,
            ``rad_off``). The default is None, for none.

        """

        inner_fact, outer_fact = np.cbrt(2), np.cbrt(3)

        peak = PeakModel(peaks_ws)

        with self.timer.section("model ellipsoids"):
            peak_radii, peak_directions = self.model_ellipsoids(
                peaks_ws, res, r_cut
            )

        with self.timer.section("IntegratePeaksShapeMD counting"):
            diagnostics = self.peaks.integrate_peaks_normalized(
                data_ws,
                peaks_ws,
                peak_radii,
                peak_directions,
                r_cut,
                background_inner_fact=inner_fact,
                background_outer_fact=outer_fact,
            )

        if diagnostics is None:
            for i in range(peak.get_number_peaks()):
                peak.set_peak_intensity(i, 0, 0)
            return

        # the peak and shell volumes are equal
        ratio = 1 / (outer_fact**3 - inner_fact**3)

        for i, diag in enumerate(diagnostics):
            pk_data, bkg_data = diag["pk_data"], diag["bkg_data"]

            # with detectors missing or a momentum band cut through the
            # peak, the fraction of it measured, from how much less exposed
            # it is than its shell
            vol_frac = 1.0
            if diag["partial"] and diag["bkg_norm"] > 0:
                exposure = diag["pk_norm"] / diag["bkg_norm"] / ratio
                vol_frac = float(np.clip(exposure, 0, 1))

            # the intensities are already normalized
            info = {
                "d3x": 0.0,
                "bkg": 0.0,
                "bkg_err": 0.0,
                "n_vox": 0,
                "vol_frac": vol_frac,
                "intens_raw": pk_data - ratio * bkg_data,
                "sig_raw": np.sqrt(pk_data + ratio**2 * bkg_data),
                "pk_data": pk_data,
                "pk_norm": 1.0,
                "bkg_data": bkg_data,
                "bkg_norm": 1.0,
                "ratio": ratio,
                "cntrt": self.cntrt,
            }

            # logged in the same call, as each call appends one entry per
            # key, so that the logs of a peak stay at the same index
            if radial is not None:
                info.update(self.radial_info(radial[i]))

            peak.add_diagnostic_info(i, info)

    def fit_radial_profiles(self, data_ws, peaks_ws, res, r_cut):
        """
        Fit each peak's profile along Q only, summed over a disc across it
        of six of the resolution model's transverse standard deviations, so
        that a peak split by misoriented grains (whose parts have the same
        |Q|) is integrated whole. The events fitted are counts, not
        background-subtracted: a reference background, if loaded, is
        instead a known part of the expected counts. The peaks' intensities
        are left unchanged; the fits are logged with the 3D integration, by
        `integrate_peaks_normalized` or `update_peak_info`.

        Parameters
        ----------
        data_ws : str
            Name of the events, cropped for normalization.
        peaks_ws : str
            Name of peaks table.
        res : ResolutionEllipsoid
            Resolution model giving each peak's shape.
        r_cut : float
            Radius of the region around each peak, which bounds the
            half-length and disc radius.

        Returns
        -------
        results : list
            Radial fit of each peak from `integrate_radial_profiles`, or
            None for every peak without a resolution model, so that every
            run logs the same keys.

        """

        peak = PeakModel(peaks_ws)
        n_peaks = peak.get_number_peaks()

        if res is None or res.model is None:
            print("no resolution model, radial fit skipped")
            return [None] * n_peaks

        if n_peaks == 0:
            return []

        with self.timer.section("radial profile fits"):
            centers = [np.array(peak.get_sample_Q(i)) for i in range(n_peaks)]
            # containment scale to standard deviations
            covariances = [
                res.predict_sample_S(i) / _CONTAINMENT_SCALE_3D
                for i in range(n_peaks)
            ]
            R = peak.get_goniometer_matrix(0)

            # the Poisson fit is of the counts, with the reference background
            # as a known part of the expected counts
            scale = self.data.background_scale(data_ws)

            results = self.data.integrate_radial_profiles(
                data_ws,
                centers,
                covariances,
                R,
                transverse_sigma=6.0,
                max_extent=r_cut,
                profile_bins=41 if self.make_plot else None,
                background="bkg" if scale is not None else None,
                background_scale=scale if scale is not None else 1.0,
            )

        return results

    @staticmethod
    def radial_info(result):
        """
        Diagnostic entries of a radial fit, NaN where there is none or it
        failed, so that every peak logs the same keys.

        Parameters
        ----------
        result : dict or None
            Radial fit of a peak from `integrate_radial_profiles`.

        Returns
        -------
        info : dict
            ``I_rad`` and ``s_rad``, the intensity and its uncertainty,
            ``rad_cov``, the coverage, and ``rad_off``, the offset in |Q|.

        """

        info = {
            "I_rad": np.nan,
            "s_rad": np.nan,
            "rad_cov": np.nan,
            "rad_off": np.nan,
        }

        if result is None:
            return info

        I, sigma = result["intensity"], result["sigma"]
        if np.isfinite(I) and np.isfinite(sigma) and sigma > 0:
            info["I_rad"] = float(I)
            info["s_rad"] = float(sigma)
            info["rad_cov"] = float(result["coverage"])
            info["rad_off"] = float(result["offset"])

        return info

    def write_radial_diagnostics(self, peaks_ws, results, run):
        """
        Write the radial fits with the 3D integration (the count or the
        profile fit), for comparison, to a diagnostic table, and plot the
        strongest.

        Parameters
        ----------
        peaks_ws : str
            Name of peaks table, already integrated.
        results : list
            Radial fit of each peak from `fit_radial_profiles`.
        run : int
            Run number, for the diagnostic table.

        """

        if all(result is None for result in results):
            return

        peak = PeakModel(peaks_ws)

        table = self.get_diagnostic_file("run#{}_radial".format(run), ".txt")
        lines = [
            "{:>6} {:>18} {:>12} {:>9} {:>12} {:>9} {:>8} {:>9} {:>9} "
            "{:>9} {:>9} {:>9} {:>12} {:>7}".format(
                "peak",
                "hkl",
                "I_count",
                "I/s",
                "I_radial",
                "I/s",
                "ratio",
                "coverage",
                "sigma_r",
                "offset",
                "half_len",
                "disc_rad",
                "reference",
                "pixels",
            )
        ]
        I_counts = []
        for i, result in enumerate(results):
            I_count = mtd[peaks_ws].getPeak(i).getIntensity()
            I_counts.append(I_count)
            s_count = mtd[peaks_ws].getPeak(i).getSigmaIntensity()
            I, sigma = result["intensity"], result["sigma"]
            hkl = "({:.0f},{:.0f},{:.0f})".format(*peak.get_hklmnp(i)[:3])
            lines.append(
                "{:6d} {:>18} {:12.4g} {:9.1f} {:12.4g} {:9.1f} {:8.3f} "
                "{:9.3f} {:9.4f} {:9.4f} {:9.4f} {:9.4f} {:12.4g} "
                "{:7d}".format(
                    i,
                    hkl,
                    I_count,
                    I_count / s_count if s_count > 0 else 0.0,
                    I,
                    I / sigma if sigma > 0 else 0.0,
                    I / I_count if I_count != 0 else np.nan,
                    result["coverage"],
                    result["radial_sigma"],
                    result["offset"],
                    result["half_length"],
                    result["disc_radius"],
                    result["reference"],
                    result["pixels"],
                )
            )

        with open(table, "w") as f:
            f.write("\n".join(lines) + "\n")

        if self.make_plot:
            # the plots are diagnostics: failing to make them must not lose
            # the integration
            with self.timer.section("radial profile plots"):
                try:
                    self.plot_radial_profiles(peaks_ws, results, I_counts)
                except Exception:
                    print("radial profile plots failed:")
                    traceback.print_exc()

    def plot_radial_profiles(self, peaks_ws, results, I_counts, n_max=100):
        """
        Plot the radial profile fits of the strongest peaks (radial I/sigma
        at least 10, at most n_max of them), one image per peak in the plots
        directory.

        Parameters
        ----------
        peaks_ws : str
            Name of peaks table.
        results : list of dict
            Radial fits, with profiles, from `integrate_radial_profiles`.
        I_counts : list
            Intensities of the count integration, for comparison.
        n_max : int, optional
            Largest number of peaks to plot. The default is 100.

        """

        peak = PeakModel(peaks_ws)

        sig_noise = [
            (r["intensity"] / r["sigma"] if r["sigma"] > 0 else 0.0)
            for r in results
        ]
        strong = [
            int(i)
            for i in np.argsort(sig_noise)[::-1][:n_max]
            if sig_noise[i] >= 10 and "profile" in results[i]
        ]
        if not strong:
            return

        orig_d = getattr(self, "orig_d", {})
        containment = np.sqrt(_CONTAINMENT_SCALE_3D)

        radial_plot = RadialProfilePlot()
        for i in strong:
            result = results[i]
            ratio = (
                result["intensity"] / I_counts[i] if I_counts[i] else np.nan
            )
            title = (
                "peak {} {}: I/sigma = {:.1f}, radial/count = {:.3f}, "
                "coverage = {:.2f}".format(
                    i,
                    "({:.0f},{:.0f},{:.0f})".format(*peak.get_hklmnp(i)[:3]),
                    sig_noise[i],
                    ratio,
                    result["coverage"],
                )
            )
            peak_name = peak.get_peak_name(i, d=orig_d.get(peak.get_hklmnp(i)))
            filename = self.get_plot_file(peak_name + "_radial")
            os.makedirs(os.path.dirname(filename), exist_ok=True)
            radial_plot.draw(
                result["profile"], title, filename, containment=containment
            )
        radial_plot.close()

    def extract_peak_counts(
        self, peaks_ws, r_cut, n_bins, peak_indices=None, event_ws="data"
    ):
        """
        Obtain raw event counts in an axis-aligned Q-sample box around
        each peak, binned straight from the events (without converting to
        MD), without normalization or ellipsoid fitting.

        Parameters
        ----------
        peaks_ws : str
            Peaks table.
        r_cut : float or ndarray, shape (n_peaks,)
            Box half-width along each Q-sample axis. A scalar applies
            the same half-width to every peak; a per-peak array (e.g.
            from `ResolutionEllipsoid.predict_roi_radii`) sizes each
            peak's box individually.
        n_bins : int
            Number of bins along each Q-sample axis.
        peak_indices : iterable of int, optional
            Only bin these peaks. Defaults to all peaks.
        event_ws : str, optional
            Name of the events, in momentum. The default is "data".

        Returns
        -------
        peak_dict : dict
            Keyed by peak index, each value a dict with "counts" (raw,
            weighted event counts), "Q0", "Q1", "Q2" (bin centers), "Q",
            "R", "lamda", "two_theta", "az_phi".

        """

        peak = PeakModel(peaks_ws)

        n_peak = peak.get_number_peaks()

        r_cuts = np.broadcast_to(r_cut, n_peak)

        indices = list(range(n_peak) if peak_indices is None else peak_indices)

        peak_dict = {}
        if not indices:
            return peak_dict

        Qs = [np.array(peak.get_sample_Q(i)) for i in indices]
        R = peak.get_goniometer_matrix(indices[0])

        boxes = self.data.bin_events_in_Q(
            event_ws, Qs, [r_cuts[i] for i in indices], R, n_bins
        )

        for i, Q, (counts, Q0, Q1, Q2) in zip(indices, Qs, boxes):
            two_theta, az_phi = peak.get_angles(i)
            peak_dict[i] = {
                "counts": counts,
                "Q0": Q0,
                "Q1": Q1,
                "Q2": Q2,
                "Q": Q,
                "R": peak.get_goniometer_matrix(i),
                "lamda": peak.get_wavelength(i),
                "two_theta": two_theta,
                "az_phi": az_phi,
            }

        return peak_dict

    def plot_peak_shape_diagnostics(self, peaks_ws, res, r_cut, n_bins):
        """
        Per-peak diagnostic figure: raw counts box (from
        `extract_peak_counts`) with the observed (whatever ellipsoid
        shape is currently stored on the peak, e.g. from
        `PeaksModel.integrate_peaks`) and model-predicted (`res`)
        ellipse cross-sections overlaid on all three 2D projections.

        When `self.prior_res` is set (an instrument prior model was
        used to size the adaptive per-peak integration radii, see
        `integrate`), a second row is prepended comparing that prior
        model's prediction against the peak's stored shape -- i.e. two
        rows per peak: prior vs. observed, then observed vs. the
        now-updated population model `res`.

        One PNG per peak, saved next to that peak's other diagnostic
        files (`extract_peak_counts`'s "..._counts.nxs", same
        peak-named subdirectory). Complements `res.plot_diagnostics`'s
        population-level obs-vs-pred scatter with a per-peak, spatial
        check of the same thing -- whether the peak's stored shape
        actually matches the counts around it, and whether the box
        (`r_cut`) used for the box display looks well-sized.

        Parameters
        ----------
        peaks_ws : str
            Peaks table.
        res : ResolutionEllipsoid
            Fitted resolution model (`fit()` already called).
        r_cut : float or ndarray, shape (n_peaks,)
            Box half-width(s) for the counts box shown behind the
            overlay -- purely for display, independent of whatever
            produced the peak's stored shape.
        n_bins : int
            Number of bins along each Q-sample axis.

        """
        peak = PeakModel(peaks_ws)

        # only the peaks with a shape are plotted, so only they are binned
        shaped = [
            i
            for i in range(peak.get_number_peaks())
            if np.all(np.isfinite(peak.get_peak_shape(i, r_cut=r_cut)[3:6]))
        ]

        peak_dict = self.extract_peak_counts(
            peaks_ws, r_cut, n_bins, peak_indices=shaped
        )

        # one figure, reused for every peak
        shape_plot = PeakShapePlot()

        for i, info in peak_dict.items():
            c0, c1, c2, r0, r1, r2, v0, v1, v2 = peak.get_peak_shape(
                i, r_cut=r_cut
            )

            if not np.all(np.isfinite([r0, r1, r2])):
                continue

            V_obs = np.column_stack([v0, v1, v2])
            S_obs = V_obs @ np.diag(np.array([r0, r1, r2]) ** 2) @ V_obs.T

            S_pred = res.predict_sample_S(i)

            sig_noise = peak.get_signal_to_noise(i)

            orig_d = self.orig_d.get(peak.get_hklmnp(i))
            peak_name = peak.get_peak_name(i, d=orig_d)

            label = "peak {} (S/N={:.1f})".format(i, sig_noise)

            grid = {
                "Q0": info["Q0"],
                "Q1": info["Q1"],
                "Q2": info["Q2"],
                "counts": info["counts"],
            }

            obs_label = "observed"
            pred_label = (
                "updated resolution model" if self.prior_res else "predicted"
            )

            samples = []

            if self.prior_res is not None:
                S_prior = self.prior_res.predict_sample_S(i)

                samples.append(
                    {
                        "label": label + " -- prior vs. observed",
                        "ellipses": [
                            {
                                "center": (c0, c1, c2),
                                "S": S_prior,
                                "label": "instrument config guess",
                                "color": "white",
                                "linestyle": "--",
                            },
                            {
                                "center": (c0, c1, c2),
                                "S": S_obs,
                                "label": obs_label,
                                "color": "red",
                                "linestyle": "-",
                            },
                        ],
                        **grid,
                    }
                )

            has_prior = self.prior_res is not None

            samples.append(
                {
                    "label": label + " -- observed vs. population model",
                    "ellipses": [
                        {
                            "center": (c0, c1, c2),
                            "S": S_obs,
                            "label": obs_label,
                            "color": "red",
                            "linestyle": "-",
                        },
                        {
                            "center": (c0, c1, c2),
                            "S": S_pred,
                            "label": pred_label,
                            "color": "white",
                            "linestyle": "-." if has_prior else "--",
                        },
                    ],
                    **grid,
                }
            )

            shape_file = self.get_plot_file(peak_name + "_shape")

            os.makedirs(os.path.dirname(shape_file), exist_ok=True)

            shape_plot.draw(samples, shape_file)

        shape_plot.close()
