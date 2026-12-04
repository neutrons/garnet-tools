from mantid.simpleapi import (
    FindPeaksMD,
    IndexPeaks,
    PredictPeaks,
    PredictSatellitePeaks,
    CentroidPeaksMD,
    IntegratePeaksMD,
    IntegrateEllipsoidsTwoStep,
    BinMD,
    PeakIntensityVsRadius,
    FilterPeaks,
    SortPeaksWorkspace,
    DeleteWorkspace,
    ExtractSingleSpectrum,
    CombinePeaksWorkspaces,
    CreatePeaksWorkspace,
    ConvertPeaksWorkspace,
    CopySample,
    CloneWorkspace,
    RenameWorkspace,
    SaveNexus,
    SaveHKLCW,
    LoadNexus,
    AddPeakHKL,
    HasUB,
    SetUB,
    mtd,
)

from mantid.kernel import V3D, SpecialCoordinateSystem
from mantid.dataobjects import PeakShapeEllipsoid, NoShape
from mantid.geometry import (
    CrystalStructure,
    ReflectionGenerator,
    ReflectionConditionFilter,
)

from mantid import config

config["Q.convention"] = "Crystallography"

import json

import numpy as np

centering_reflection = {
    "P": "Primitive",
    "I": "Body centred",
    "F": "All-face centred",
    "R": "Rhombohedrally centred, obverse",  # rhomb/hex axes
    "R(obv)": "Rhombohedrally centred, obverse",  # hex axes
    "R(rev)": "Rhombohedrally centred, reverse",  # hex axes
    "Robv": "Rhombohedrally centred, obverse",  # hex axes
    "Rrev": "Rhombohedrally centred, reverse",  # hex axes
    "A": "A-face centred",
    "B": "B-face centred",
    "C": "C-face centred",
}

diagnostic_keys = [
    "run",
    "h",
    "k",
    "l",
    "m",
    "n",
    "p",
    "d3x",
    "bkg",
    "bkg_err",
    "vol_frac",
    "n_vox",
    "intens_raw",
    "sig_raw",
    "pk_data",
    "pk_norm",
    "bkg_data",
    "bkg_norm",
    "ratio",
    "I_1d_0",
    "s_1d_0",
    "I_1d_1",
    "s_1d_1",
    "I_1d_2",
    "s_1d_2",
    "I_2d_0",
    "s_2d_0",
    "I_2d_1",
    "s_2d_1",
    "I_2d_2",
    "s_2d_2",
    "I_3d",
    "s_3d",
    "I_ell",
    "s_ell",
    "I_prof",
    "s_prof",
    "I_fit",
    "s_fit",
    "bkg_fit",
    "s_bkg_fit",
    "I_rad",
    "s_rad",
    "rad_cov",
    "rad_off",
    "Qx",
    "Qy",
    "Qz",
    "cntrt",
]


class PeaksModel:
    def __init__(self):
        self.edge_pixels = 0
        self.monitor_count = 1

    def reset_satellites(self, peaks):
        mod_mnp = []
        mod_hkl = []

        for peak in mtd[peaks]:
            hkl = peak.getHKL()
            int_hkl = peak.getIntHKL()
            int_mnp = peak.getIntMNP()
            if int_mnp.norm2() > 0:
                mod_mnp.append(np.array(int_mnp))
                mod_hkl.append(np.array(hkl - int_hkl))

        ol = mtd[peaks].sample().getOrientedLattice()

        if len(mod_mnp) > 0:
            mod_vec = np.linalg.pinv(mod_mnp) @ np.array(mod_hkl)

            self.mod_vec_1 = V3D(*mod_vec[0])
            self.mod_vec_2 = V3D(*mod_vec[1])
            self.mod_vec_3 = V3D(*mod_vec[2])
            ol.setModVec1(self.mod_vec_1)
            ol.setModVec2(self.mod_vec_2)
            ol.setModVec3(self.mod_vec_3)

            ol.setModUB(ol.getUB() @ ol.getModHKL())

            max_order = ol.getMaxOrder()

            self.max_order = max_order if max_order > 0 else 1
            self.modUB = ol.getModUB().copy()
            self.modHKL = ol.getModHKL().copy()

            ol.setMaxOrder(self.max_order)

        else:
            self.max_order = 0
            self.modUB = np.zeros((3, 3))
            self.modHKL = np.zeros((3, 3))
            self.mod_vec_1 = V3D(0, 0, 0)
            self.mod_vec_2 = V3D(0, 0, 0)
            self.mod_vec_3 = V3D(0, 0, 0)

            ol.setMaxOrder(self.max_order)

            ol.setModVec1(self.mod_vec_1)
            ol.setModVec2(self.mod_vec_2)
            ol.setModVec3(self.mod_vec_3)

            ol.setModUB(self.modUB)

    def find_peaks(self, md, peaks, min_Q, density=50, max_peaks=1000):
        """
        Harvest strong peak locations from Q-sample into a peaks table.

        Parameters
        ----------
        md : str
            Name of Q-sample.
        peaks : str
            Name of peaks table.
        min_Q : float
            Minimum Q-spacing enforcing lower limit of peak spacing.
        density : int, optional
            Threshold density. The default is 1000.
        max_peaks : int, optional
            Maximum number of peaks to find. The default is 50.

        """

        FindPeaksMD(
            InputWorkspace=md,
            PeakDistanceThreshold=min_Q,
            MaxPeaks=max_peaks,
            PeakFindingStrategy="VolumeNormalization",
            DensityThresholdFactor=density,
            EdgePixels=self.edge_pixels,
            OutputWorkspace=peaks,
        )

    def scan_threshold(self, md, peaks, min_Q, min_found=50):
        """
        Scan peak density threshold from predicted peaks and minimum Q.

        Parameters
        ----------
        md : str
            Name of Q-sample.
        peaks : str
            Name of predicted peaks table.
        min_Q : float
            Minimum Q-spacing enforcing lower limit of peak spacing.
        min_found : int, optional
            Minimum number of found peaks desired for UB determination.
            The default is 50.

        """

        predict_peaks = mtd[peaks].getNumberPeaks()

        thresholds = np.logspace(1, 6, 50)
        found = []
        indexed = []

        for threshold in thresholds:
            self.find_peaks(md, peaks, min_Q, threshold, predict_peaks)
            self.index_peaks(peaks)
            found.append(mtd[peaks].getNumberPeaks())
            self.remove_unindexed_peaks(peaks)
            indexed.append(mtd[peaks].getNumberPeaks())

        found = np.array(found)
        indexed = np.array(indexed)

        i_max = np.where(indexed == np.nanmax(indexed))[0]
        thr_at_max = thresholds[i_max[-1]]

        meets_min = np.where(indexed <= min_found)[0]
        thr_at_min = (
            thresholds[meets_min[0]] if meets_min.size else thresholds[-1]
        )

        target_threshold = np.sqrt(thr_at_max * thr_at_min)

        i_best = np.nanargmin(np.abs(thresholds - target_threshold))
        threshold = thresholds[i_best]

        self.find_peaks(md, peaks, min_Q, threshold, predict_peaks)
        self.index_peaks(peaks)
        self.remove_unindexed_peaks(peaks)

        return thresholds, found, indexed, threshold

    def index_peaks(self, peaks, tol=0.15):
        IndexPeaks(
            PeaksWorkspace=peaks,
            Tolerance=tol,
            RoundHKLs=True,
        )

    def remove_aluminum_contamination(self, peaks, d_min, d_max, delta=0.1):
        aluminum = CrystalStructure(
            "4.05 4.05 4.05", "F m -3 m", "Al 0 0 0 1.0 0.005"
        )

        generator = ReflectionGenerator(aluminum)

        hkls = generator.getHKLsUsingFilter(
            d_min, d_max, ReflectionConditionFilter.StructureFactor
        )

        ds = list(generator.getDValues(hkls))

        for peak in mtd[peaks]:
            d_spacing = peak.getDSpacing()
            Q_mod = 2 * np.pi / d_spacing
            for d in ds:
                Q = 2 * np.pi / d
                if Q - delta < Q_mod < Q + delta:
                    peak.setRunNumber(-1)

        FilterPeaks(
            InputWorkspace=peaks,
            OutputWorkspace=peaks,
            FilterVariable="RunNumber",
            FilterValue="-1",
            Operator="!=",
            Criterion="!=",
            BankName="None",
        )

    def centroid_peaks(self, md, peaks, peak_radius):
        """
        Re-center peak locations using centroid within given radius

        Parameters
        ----------
        md : str
            Name of Q-sample.
        peaks : str
            Name of peaks table.
        peak_radius : float
            Integration region radius.

        """

        CentroidPeaksMD(
            InputWorkspace=md,
            PeakRadius=peak_radius,
            PeaksWorkspace=peaks,
            OutputWorkspace=peaks,
        )

    def integrate_peaks(
        self,
        md,
        peaks,
        peak_radius,
        radius_scale=0,
        background_inner_fact=np.cbrt(2),
        background_outer_fact=np.cbrt(3),
        method="ellipsoid",
        centroid=True,
        update=True,
        integrate_if_on_edge=True,
        mask_edge_tubes=False,
    ):
        """
        Integrate peaks using spherical or ellipsoidal regions.
        Ellipsoid integration adapts itself to the peak distribution.

        Parameters
        ----------
        md : str
            Name of Q-sample.
        peaks : str
            Name of peaks table.
        peak_radius : float
            Integration region radius.
        radius_scale : float, optional
            Radius scale factor with \|Q\|. The default is 0.
        background_inner_fact : float, optional
            Factor of peak radius for background shell. The default is cbrt(2).
        background_outer_fact : float, optional
            Factor of peak radius for background shell. The default is cbrt(3).
        method : str, optional
            Integration method. The default is 'sphere'.
        centroid : bool, optional
            Shift peak position to centroid. The default is True.
        update : bool, optional
            Update peak position. The defualt is True.
        integrate_if_on_edge : bool, optional
            Integrate (with a truncated, biased shape) a peak whose
            region extends past a detector panel/tube boundary instead
            of excluding it. The default is True.
        mask_edge_tubes : bool, optional
            Exclude peaks landing on a detector's edge tubes/columns
            entirely. The default is False.

        """

        background_inner_radius = peak_radius * background_inner_fact
        background_outer_radius = peak_radius * background_outer_fact

        adaptive = True if radius_scale else False

        IntegratePeaksMD(
            InputWorkspace=md,
            PeaksWorkspace=peaks,
            PeakRadius=peak_radius,
            BackgroundInnerRadius=background_inner_radius,
            BackgroundOuterRadius=background_outer_radius,
            UseOnePercentBackgroundCorrection=True,
            Ellipsoid=True if method == "ellipsoid" else False,
            FixQAxis=False,
            FixMajorAxisLength=False,
            UseCentroid=centroid,
            MaxIterations=5,
            ReplaceIntensity=True,
            IntegrateIfOnEdge=integrate_if_on_edge,
            AdaptiveQBackground=adaptive,
            AdaptiveQMultiplier=radius_scale,
            MaskEdgeTubes=mask_edge_tubes,
            OutputWorkspace=peaks,
        )

        if method == "sphere" and centroid:
            self.centroid_peaks(md, peaks, peak_radius)

        if update:
            for peak in mtd[peaks]:
                Q0, Q1, Q2 = peak.getQSampleFrame()

                shape = peak.getPeakShape()

                shape_dict = eval(shape.toJSON())

                if "translation0" in shape_dict.keys():
                    Q0 += shape_dict["translation0"]
                    Q1 += shape_dict["translation1"]
                    Q2 += shape_dict["translation2"]

                    R = peak.getGoniometerMatrix()

                    Q = np.array([Q0, Q1, Q2])
                    Qx, Qy, Qz = R @ Q

                    if -4 * np.pi * Qz / np.linalg.norm(Q) ** 2 > 0:
                        peak.setQSampleFrame(V3D(Q0, Q1, Q2))

    def integrate_ellipsoids(
        self,
        data,
        peaks,
        peak_radius,
        cutoff=10,
    ):
        """
        Integrate peaks using ellipsoidal regions.
        Ellipsoid integration adapts itself to the peak distribution.

        Parameters
        ----------
        data : str
            Name of event workspace.
        peaks : str
            Name of peaks table.
        peak_radius : float
            Integration region radius.
        cutoff : float
            Weak peak threshold. Default is 10.
        """

        IntegrateEllipsoidsTwoStep(
            InputWorkspace=data,
            PeaksWorkspace=peaks,
            RegionRadius=peak_radius,
            SpecifySize=False,
            UseOnePercentBackgroundCorrection=True,
            IntegrateIfOnEdge=True,
            AdaptiveQBackground=False,
            AdaptiveQMultiplier=0,
            WeakPeakThreshold=cutoff,
            OutputWorkspace=peaks,
        )

    def integrate_peaks_with_radii(
        self,
        md,
        peaks,
        peak_radii,
        background_inner_fact=np.cbrt(2),
        background_outer_fact=np.cbrt(3),
        centroid=True,
        update=True,
    ):
        """
        Integrate peaks using sp ellipsoidal regions.
        Ellipsoid integration adapts itself to the peak distribution.

        Parameters
        ----------
        md : str
            Name of Q-sample.
        peaks : str
            Name of peaks table.
        peak_radii : list
            Integration region radii.
        background_inner_fact : float, optional
            Factor of peak radius for background shell. The default is cbrt(2).
        background_outer_fact : float, optional
            Factor of peak radius for background shell. The default is cbrt(3).
        centroid : bool, optional
            Shift peak position to centroid. The default is True.
        update : bool, optional
            Update peak position. The defualt is True.

        """

        for i, radius in enumerate(peak_radii):
            FilterPeaks(
                InputWorkspace=peaks,
                OutputWorkspace="tmp",
                FilterVariable="RunNumber",
                FilterValue=i + 1,
                Operator="=",
            )

            self.integrate_peaks(
                md,
                "tmp",
                radius,
                method="ellipsoid",
                background_inner_fact=background_inner_fact,
                background_outer_fact=background_outer_fact,
                centroid=centroid,
                update=update,
            )

            if i == 0:
                CloneWorkspace(
                    InputWorkspace="tmp", OutputWorkspace=peaks + "_tmp"
                )
            else:
                CombinePeaksWorkspaces(
                    LHSWorkspace="tmp",
                    RHSWorkspace=peaks + "_tmp",
                    OutputWorkspace=peaks + "_tmp",
                )

        RenameWorkspace(InputWorkspace=peaks + "_tmp", OutputWorkspace=peaks)

        DeleteWorkspace(Workspace="tmp")

    def integrate_peaks_normalized(
        self,
        data,
        peaks,
        peak_radii,
        peak_directions,
        region_radius,
        background_inner_fact=np.cbrt(2),
        background_outer_fact=np.cbrt(3),
        solid_angle="sa",
        flux="flux",
        profile_fit=False,
        adjust_center=False,
        adjust_shape=False,
        min_signal_to_noise=10.0,
        max_shape_change=2.0,
        max_center_shift=3.0,
    ):
        """
        Integrate peaks in ellipsoids, normalized by flux and solid angle
        along each detector's trajectory through them (as MDNorm, but
        without binning). The peaks' own shapes are left unchanged.

        By default the events inside each ellipsoid less those in its
        background shell are counted. With profile_fit, a Gaussian whose
        standard deviations are the radii is fitted instead, and its center
        and shape may be refined too.

        Parameters
        ----------
        data : str
            Name of events, cropped for normalization.
        peaks : str
            Name of peaks table.
        peak_radii : list
            Principal radii of each peak's ellipsoid.
        peak_directions : list
            Principal axes (columns) of each peak's ellipsoid in Q-lab.
        region_radius : float
            Radius of the events considered around each peak.
        background_inner_fact : float, optional
            Factor of peak radii for background shell. The default is cbrt(2).
        background_outer_fact : float, optional
            Factor of peak radii for background shell. The default is cbrt(3).
        solid_angle : str, optional
            Name of solid angle workspace. The default is "sa".
        flux : str, optional
            Name of integrated flux workspace. The default is "flux".
        profile_fit : bool, optional
            Fit a Gaussian instead of counting. The default is False.
        adjust_center : bool, optional
            With profile_fit, refine each peak's center. The default is False.
        adjust_shape : bool, optional
            With profile_fit, refine the shape of each peak with at least
            min_signal_to_noise. The default is False.
        min_signal_to_noise : float, optional
            Smallest intensity over sigma for which a shape is refined. The
            default is 10.
        max_shape_change : float, optional
            Largest factor by which a refined standard deviation may change.
            The default is 2.
        max_center_shift : float, optional
            With adjust_shape and adjust_center, the largest distance a
            refined center may move, in standard deviations of the peak's
            ellipsoid along each of its axes. The default is 3.

        Returns
        -------
        diagnostics : list or None
            For each peak, counts and normalization in the peak (or fit
            region) and the shell, whether the peak is only partly covered
            by the detectors or momentum band, and whether its shape was
            refined, with the refined standard deviations, Q-lab axes
            (columns) and center offset, and the time spent integrating
            it; None if integration failed.

        """

        # not in Mantid releases before mantidproject/mantid#42501
        from mantid.simpleapi import IntegratePeaksShapeMD

        shapes = peaks + "_shapes"
        table = peaks + "_diagnostics"

        CloneWorkspace(InputWorkspace=peaks, OutputWorkspace=shapes)

        for i, (radii, V) in enumerate(zip(peak_radii, peak_directions)):
            radii = np.asarray(radii)
            shape = PeakShapeEllipsoid(
                [V3D(*V[:, j]) for j in range(3)],
                list(radii),
                list(radii * background_inner_fact),
                list(radii * background_outer_fact),
                SpecialCoordinateSystem.QLab,
            )
            mtd[shapes].getPeak(i).setPeakShape(shape)

        try:
            IntegratePeaksShapeMD(
                InputWorkspace=data,
                PeaksWorkspace=shapes,
                RegionRadius=region_radius,
                ProfileFit=profile_fit,
                AdjustCenter=adjust_center,
                AdjustShape=adjust_shape,
                AdjustShapeMinSignalToNoise=min_signal_to_noise,
                MaxShapeChange=max_shape_change,
                MaxCenterShift=max_center_shift,
                SolidAngleWorkspace=solid_angle,
                FluxWorkspace=flux,
                OutputWorkspace=shapes,
                OutputDiagnosticsWorkspace=table,
            )
        except RuntimeError as e:
            print("Exception integrating peaks: {}".format(e))
            DeleteWorkspace(Workspace=shapes)
            return None

        diagnostics = []
        for i, peak in enumerate(mtd[shapes]):
            mtd[peaks].getPeak(i).setIntensity(peak.getIntensity())
            mtd[peaks].getPeak(i).setSigmaIntensity(peak.getSigmaIntensity())

            shape = json.loads(peak.getPeakShape().toJSON())
            sigmas = np.array([shape["radius{}".format(j)] for j in range(3)])
            V = np.column_stack(
                [
                    [float(v) for v in shape["direction{}".format(j)].split()]
                    for j in range(3)
                ]
            )
            offset = np.array(
                [shape.get("translation{}".format(j), 0.0) for j in range(3)]
            )

            diagnostics.append(
                {
                    "pk_data": mtd[table].cell("CountsPeak", i),
                    "pk_norm": mtd[table].cell("NormPeak", i),
                    "bkg_data": mtd[table].cell("CountsShell", i),
                    "bkg_norm": mtd[table].cell("NormShell", i),
                    "partial": mtd[table].cell("ClippedByMomentumRange", i)
                    or mtd[table].cell("MaskedDetectors", i),
                    "shape_adjusted": mtd[table].cell("ShapeAdjusted", i),
                    "fit_seconds": (
                        mtd[table].cell("FitSeconds", i)
                        if "FitSeconds" in mtd[table].getColumnNames()
                        else 0.0
                    ),
                    "sigmas": sigmas,
                    "directions": V,
                    "offset": offset,
                }
            )

        DeleteWorkspace(Workspace=shapes)
        DeleteWorkspace(Workspace=table)

        return diagnostics

    def renumber_by_size(self, peaks, n=None):
        """
        Renumber peak RunNumbers 1..n ordered by observed peak shape size.

        Bins peaks by their currently-stored peak shape's largest radius
        (set by a prior integrate_peaks/integrate_ellipsoids call) into n
        equal-count bins, smallest (RunNumber=1) to largest (RunNumber=n)
        -- for use with integrate_peaks_with_radii, which selects each
        radius's peak group by RunNumber. Call stash_run_number first to
        preserve the real run numbers, and restore_run_number after
        re-integrating.

        Parameters
        ----------
        peaks : str
            Name of peaks table.
        n : int or None
            Number of size bins. Defaults to one bin per peak.

        Returns
        -------
        radii_bins : ndarray, shape (n_bins,)
            Mean largest radius of the peaks assigned to each bin,
            ordered from smallest (bin 1) to largest (bin n).

        """
        ws = mtd[peaks]
        n_peaks = ws.getNumberPeaks()

        max_radii = np.zeros(n_peaks)
        for i in range(n_peaks):
            shape = ws.getPeak(i).getPeakShape()
            name = shape.shapeName()

            if name in ("ellipsoid", "spherical"):
                d = eval(shape.toJSON())
                if name == "ellipsoid":
                    max_radii[i] = max(
                        d["radius0"], d["radius1"], d["radius2"]
                    )
                else:
                    max_radii[i] = d["radius"]

        n_bins = n_peaks if (n is None) else int(n)
        n_bins = max(1, min(n_bins, n_peaks))

        order = np.argsort(max_radii)
        sorted_radii = max_radii[order]

        bin_number = np.empty(n_peaks, dtype=int)
        bin_indices = [[] for _ in range(n_bins)]
        for rank, peak_idx in enumerate(order):
            b = rank * n_bins // n_peaks
            bin_number[peak_idx] = b + 1
            bin_indices[b].append(rank)

        for i in range(n_peaks):
            ws.getPeak(i).setRunNumber(int(bin_number[i]))

        radii_bins = np.array(
            [sorted_radii[idx].mean() for idx in bin_indices]
        )
        return radii_bins

    def intensity_vs_radius(
        self,
        md,
        peaks,
        peak_radius,
        background_inner_fact=1,
        background_outer_fact=1.5,
        steps=51,
        fix=False,
    ):
        """
        Integrate peak intensity with radius varying from zero to cut off.

        Parameters
        ----------
        md : str
            Name of Q-sample.
        peaks : str
            Name of peaks table.
        peak_radius : float
            Integration region radius cut off.
        background_inner_fact : float, optional
            Factor of peak radius for background shell. The default is 1
        background_outer_fact : float, optional
            Factor of peak radius for background shell. The default is 1.5.
        steps : int, optional
            Number of integration steps. The default is 101.
        fix : bool, optional
            Fix the background shell size

        Returns
        -------

        radius : list
            Peak radius.
        sig_noise : list
            Peak signal/noise ratio at lowest threshold.
        intens : list
            Peak intensity.

        """

        background_inner_rad = (
            background_inner_fact * peak_radius if fix else 0
        )
        background_outer_rad = (
            background_outer_fact * peak_radius if fix else 0
        )

        background_inner_fact = 0 if fix else background_inner_fact
        background_outer_fact = 0 if fix else background_outer_fact

        PeakIntensityVsRadius(
            InputWorkspace=md,
            PeaksWorkspace=peaks,
            RadiusStart=0.0,
            RadiusEnd=peak_radius,
            NumSteps=steps,
            BackgroundInnerFactor=background_inner_fact,
            BackgroundOuterFactor=background_outer_fact,
            BackgroundInnerRadius=background_inner_rad,
            BackgroundOuterRadius=background_outer_rad,
            OutputWorkspace=peaks + "_intens_vs_rad",
            OutputWorkspace2=peaks + "_sig/noise_vs_rad",
        )

        n = mtd[peaks + "_sig/noise_vs_rad"].getNumberHistograms()

        ExtractSingleSpectrum(
            InputWorkspace=peaks + "_sig/noise_vs_rad",
            OutputWorkspace=peaks + "_sig/noise_vs_rad/strong",
            WorkspaceIndex=n - 1,
        )

        peak_radius = (
            mtd[peaks + "_sig/noise_vs_rad/strong"].extractX().ravel()
        )
        sig_noise = mtd[peaks + "_sig/noise_vs_rad/strong"].extractY().ravel()

        # ol = mtd['peaks'].sample().getOrientedLattice()
        # hkls = mtd[peaks+'_intens_vs_rad'].getAxis(1).extractValues()
        # hkls = [np.array(hkl.split(' ')).astype(float) for hkl in hkls]
        lamda = np.array([peak.getWavelength() for peak in mtd[peaks]])

        y = mtd[peaks + "_intens_vs_rad"].extractY()
        x = mtd[peaks + "_intens_vs_rad"].extractX()
        e = mtd[peaks + "_intens_vs_rad"].extractE()

        return peak_radius, sig_noise, x, y, e, lamda

    def intensity_profile(
        self,
        md,
        peaks,
        peak_radius,
        background_inner_fact=1,
        background_outer_fact=1.5,
    ):
        """
        Integrate peak intensity as profile.

        Parameters
        ----------
        md : str
            Name of Q-sample.
        peaks : str
            Name of peaks table.
        peak_radius : float
            Integrat region radius cut off.
        background_inner_fact : float, optional
            Factor of peak radius for background shell. The default is 1.
        background_outer_fact : float, optional
            Factor of peak radius for background shell. The default is 1.5.

        Returns
        -------

        x : list
            Peak profile.
        y : list
            Peak intensity.
        lamda : list
            Peak wavelength.

        """

        background_inner_radius = peak_radius * background_inner_fact
        background_outer_radius = peak_radius * background_outer_fact

        length = 4 * peak_radius

        IntegratePeaksMD(
            InputWorkspace=md,
            PeakRadius=peak_radius,
            BackgroundInnerRadius=background_inner_radius,
            BackgroundOuterRadius=background_outer_radius,
            UseOnePercentBackgroundCorrection=True,
            Cylinder=True,
            CylinderLength=length,
            PercentBackground=15,
            ProfileFunction="NoFit",
            PeaksWorkspace=peaks,
            OutputWorkspace=peaks + "_profile",
        )

        lamda = np.array(mtd["peaks"].column(5))

        x = ((mtd["ProfilesData"].extractX() + 1) / 100 - 0.5) * length
        y = mtd["ProfilesData"].extractY()

        return x, y, lamda

    def intensity_projection(
        self,
        md,
        peaks,
        peak_radius,
        background_inner_fact=1,
        background_outer_fact=1.5,
    ):
        """
        Integrate peak intensity as profile.

        Parameters
        ----------
        md : str
            Name of Q-sample.
        peaks : str
            Name of peaks table.
        peak_radius : float
            Integrat region radius cut off.
        background_inner_fact : float, optional
            Factor of peak radius for background shell. The default is 1.
        background_outer_fact : float, optional
            Factor of peak radius for background shell. The default is 1.5.

        Returns
        -------

        x : list
            Peak projection.
        y : list
            Peak intensity.
        theta : list
            Peak angle.

        """

        background_inner_radius = peak_radius * background_inner_fact
        background_outer_radius = peak_radius * background_outer_fact

        IntegratePeaksMD(
            InputWorkspace=md,
            PeakRadius=peak_radius,
            BackgroundInnerRadius=background_inner_radius,
            BackgroundOuterRadius=background_outer_radius,
            UseOnePercentBackgroundCorrection=True,
            Ellipsoid=True,
            FixQAxis=True,
            FixMajorAxisLength=False,
            MaxIterations=3,
            PeaksWorkspace=peaks,
            OutputWorkspace=peaks + "_projection",
        )

        two_theta = []
        radius = []
        intensity = []

        for peak in mtd[peaks + "_projection"]:
            tt = peak.getScattering()
            I = peak.getIntensity()
            Q = peak.getQSampleFrame()

            shape_dict = eval(peak.getPeakShape().toJSON())

            v0 = [float(val) for val in shape_dict["direction0"].split(" ")]
            v1 = [float(val) for val in shape_dict["direction1"].split(" ")]
            v2 = [float(val) for val in shape_dict["direction2"].split(" ")]

            r0 = shape_dict["radius0"]
            r1 = shape_dict["radius1"]
            r2 = shape_dict["radius2"]

            W = np.column_stack([v0, v1, v2])
            V = np.diag([r0**2, r1**2, r2**2])

            A = (W @ V) @ W.T

            n = Q / np.linalg.norm(Q)

            P = np.eye(3) - np.outer(n, n)

            A_proj = P @ A @ P

            i = np.abs(n).argmax()
            cov = np.delete(np.delete(A_proj, i, axis=0), i, axis=1)

            two_theta.append(np.rad2deg(tt))
            radius.append(np.sqrt(np.linalg.eigvals(cov).max()))
            intensity.append(I)

        theta = np.array(two_theta) / 2
        y = np.array(intensity)
        x = np.array(radius)

        return x, y, theta

    def get_number_peaks(self):
        return self.peaks.getNumberPeaks()

    def extract_peaks_roi(self, md, peaks, r_cut, n_bins=21):
        signals = []
        weights = []
        d2s = []
        lamdas = []

        for peak in mtd[peaks]:
            Q = peak.getQSampleFrame()
            lamda = peak.getWavelength()

            extents = [
                Q[0] - r_cut,
                Q[0] + r_cut,
                Q[1] - r_cut,
                Q[1] + r_cut,
                Q[2] - r_cut,
                Q[2] + r_cut,
            ]

            BinMD(
                InputWorkspace=md,
                AxisAligned=False,
                BasisVector0="Q_sample_x,Angstrom^-1,1.0,0.0,0.0",
                BasisVector1="Q_sample_y,Angstrom^-1,0.0,1.0,0.0",
                BasisVector2="Q_sample_z,Angstrom^-1,0.0,0.0,1.0",
                OutputExtents=extents,
                OutputBins=[n_bins, n_bins, n_bins],
                OutputWorkspace="_md_bin",
            )

            signal = mtd["_md_bin"].getSignalArray().copy()
            weight = 1 / mtd["_md_bin"].getErrorSquaredArray()

            dims = [
                mtd["_md_bin"].getDimension(i)
                for i in range(mtd["_md_bin"].getNumDims())
            ]

            xs = [
                np.linspace(
                    dim.getMinimum(), dim.getMaximum(), dim.getNBoundaries()
                )
                for dim in dims
            ]

            xs = [0.5 * (x[1:] + x[:-1]) - Q[i] for i, x in enumerate(xs)]

            x, y, z = np.meshgrid(*xs, indexing="ij")

            mask = (signal > 0) & np.isfinite(weight)

            if mask.sum() > 5:
                d2s.append(x[mask] ** 2 + y[mask] ** 2 + z[mask] ** 2)
                lamdas.append(lamda)

                signals.append(signal[mask])
                weights.append(weight[mask])

        return signals, weights, d2s, lamdas

    def get_max_d_spacing(self, ws):
        """
        Obtain the maximum d-spacing from the oriented lattice.

        Parameters
        ----------
        ws : str
            Workspace with UB defined on oriented lattice.

        Returns
        -------
        d_max : float
            Maximum d-spacing.

        """

        if HasUB(Workspace=ws):
            if hasattr(mtd[ws], "sample"):
                ol = mtd[ws].sample().getOrientedLattice()
            else:
                for i in range(mtd[ws].getNumExperimentInfo()):
                    sample = mtd[ws].getExperimentInfo(i).sample()
                    if sample.hasOrientedLattice():
                        ol = sample.getOrientedLattice()
                        SetUB(Workspace=ws, UB=ol.getUB())
                ol = mtd[ws].getExperimentInfo(i).sample().getOrientedLattice()

            return 1 / min([ol.astar(), ol.bstar(), ol.cstar()])

    def get_UB(self, ws):
        """
        Obtain UB from the oriented lattice.

        Parameters
        ----------
        ws : str
            Workspace with UB defined on oriented lattice.

        Returns
        -------
        UB : 2d-array
            UB matrix.

        """

        if HasUB(Workspace=ws):
            if hasattr(mtd[ws], "sample"):
                ol = mtd[ws].sample().getOrientedLattice()
            else:
                ol = mtd[ws].getExperimentInfo(0).sample().getOrientedLattice()

            return ol.getUB().copy()

    def predict_peaks(self, ws, peaks, centering, d_min, lamda_min, lamda_max):
        """
        Predict peak Q-sample locations with UB and lattice centering.

        +--------+----------------------------------------+
        | Symbol | Reflection condition                   |
        +========+========================================+
        | P      | None                                   |
        +--------+----------------------------------------+
        | I      | :math:`h+k+l=2n`                       |
        +--------+----------------------------------------+
        | F      | :math:`h,k,l` unmixed                  |
        +--------+----------------------------------------+
        | R      | :math:`-h+k+l=3n` or :math:`-h+k+l=3n` |
        +--------+----------------------------------------+
        | R(obv) | :math:`-h+k+l=3n`                      |
        +--------+----------------------------------------+
        | R(rev) | :math:`h-k+l=3n`                       |
        +--------+----------------------------------------+
        | A      | :math:`k+l=2n`                         |
        +--------+----------------------------------------+
        | B      | :math:`l+h=2n`                         |
        +--------+----------------------------------------+
        | C      | :math:`h+k=2n`                         |
        +--------+----------------------------------------+

        Note
        ----
        R-centering refers to obverse/reverse conditions, a common twin law.

        Parameters
        ----------
        ws : str
            Name of workspace to predict peaks with UB.
        peaks : str
            Name of peaks table.
        centering : str
            Lattice centering that provides the reflection condition.
        d_min : float
            The lower d-spacing resolution to predict peaks.
        lamda_min, lamda_max : float
            The wavelength band over which to predict peaks.

        """

        refl_cond = centering_reflection[centering]

        if centering == "R":  # obverse/reverse
            obv_rev = ["R(obv)", "R(rev)"]
            refl_conds = [centering_reflection[rc] for rc in obv_rev]
        else:
            refl_conds = [centering_reflection[centering]]

        for i, refl_cond in enumerate(refl_conds):
            peaks_cond = peaks + "_{}".format(refl_cond)

            PredictPeaks(
                InputWorkspace=ws,
                WavelengthMin=lamda_min,
                WavelengthMax=lamda_max,
                MinDSpacing=d_min,
                MaxDSpacing="inf",
                ReflectionCondition=refl_cond,
                RoundHKL=True,
                EdgePixels=self.edge_pixels,
                OutputWorkspace=peaks_cond,
            )

            if i == 0:
                CloneWorkspace(
                    InputWorkspace=peaks_cond, OutputWorkspace=peaks
                )
            else:
                CombinePeaksWorkspaces(
                    LHSWorkspace=peaks,
                    RHSWorkspace=peaks_cond,
                    OutputWorkspace=peaks,
                )

        self.remove_duplicate_peaks(peaks)

    def predict_modulated_peaks(
        self,
        peaks,
        centering,
        d_min,
        lamda_min,
        lamda_max,
        mod_vec_1=[0, 0, 0],
        mod_vec_2=[0, 0, 0],
        mod_vec_3=[0, 0, 0],
        max_order=0,
        cross_terms=False,
    ):
        """
        Predict the modulated peak positions based on main peaks.

        Parameters
        ----------
        ws : str
            Name of workspace to predict peaks with UB.
        peaks : str
            Name of main peaks table.
        centering : str
            Lattice centering that provides the reflection condition.
        d_min : float
            The lower d-spacing resolution to predict peaks.
        lamda_min, lamda_max : float
            The wavelength band over which to predict peaks.
        mod_vec_1, mod_vec_2, mod_vec_3 : list, optional
            Modulation vectors. The default is [0,0,0].
        max_order : int, optional
            Maximum order greater than zero for satellites. The default is 0.
        cross_terms : bool, optional
            Include modulation cross terms. The default is False.

        """

        d_max = self.get_max_d_spacing(peaks)

        sat_peaks = peaks + "_sat"

        PredictSatellitePeaks(
            Peaks=peaks,
            SatellitePeaks=sat_peaks,
            ModVector1=mod_vec_1,
            ModVector2=mod_vec_2,
            ModVector3=mod_vec_3,
            MaxOrder=max_order,
            CrossTerms=cross_terms,
            IncludeIntegerHKL=False,
            IncludeAllPeaksInRange=True,
            WavelengthMin=lamda_min,
            WavelengthMax=lamda_max,
            MinDSpacing=d_min,
            MaxDSpacing=d_max * 10,
        )

        for no in range(mtd[sat_peaks].getNumberPeaks()):
            peak = mtd[sat_peaks].getPeak(no)
            h, k, l = [int(val) for val in peak.getIntHKL()]

            forbidden = False
            if centering == "I":
                if (h + k + l) % 2 != 0:
                    forbidden = True
            elif centering == "F":
                if not ((h % 2 == 0) == (k % 2 == 0) == (l % 2 == 0)):
                    forbidden = True
            elif centering == "A":
                if h % 2 != 0:
                    forbidden = True
            elif centering == "B":
                if k % 2 != 0:
                    forbidden = True
            elif centering == "C":
                if l % 2 != 0:
                    forbidden = True
            elif centering == "R":
                if (-h + k + l) % 3 != 0 and (h - k + l) % 3 != 0:
                    forbidden = True
            elif centering == "R(obv)":
                if (-h + k + l) % 3 != 0:
                    forbidden = True
            elif centering == "R(rev)":
                if (h - k + l) % 3 != 0:
                    forbidden = True

            if forbidden:
                peak.setRunNumber(-1)

        CombinePeaksWorkspaces(
            LHSWorkspace=peaks, RHSWorkspace=sat_peaks, OutputWorkspace=peaks
        )

        FilterPeaks(
            InputWorkspace=peaks,
            OutputWorkspace=peaks,
            FilterVariable="RunNumber",
            FilterValue=-1,
            Operator="!=",
        )

        ol = mtd[peaks].sample().getOrientedLattice()

        ol.setMaxOrder(max_order)
        ol.setModVec1(V3D(*mod_vec_1))
        ol.setModVec2(V3D(*mod_vec_2))
        ol.setModVec3(V3D(*mod_vec_3))

        DeleteWorkspace(Workspace=sat_peaks)

    def predict_satellite_peaks(
        self,
        peaks_ws,
        data_ws,
        centering,
        lamda_min,
        lamda_max,
        d_min,
        mod_vec_1=[0, 0, 0],
        mod_vec_2=[0, 0, 0],
        mod_vec_3=[0, 0, 0],
        max_order=0,
        cross_terms=False,
    ):
        """
        Locate satellite peaks from goniometer angles.

        Parameters
        ----------
        peaks_ws : str
            Reference peaks table.
        data_ws : str
            Q-sample data with goniometer(s).
        centering : str
            Lattice centering that provides the reflection condition.
        lamda_min : float
            Minimum wavelength.
        lamda_max : float
            Maximum wavelength.
        d_min : float
            The lower d-spacing resolution to predict peaks.
        mod_vec_1, mod_vec_2, mod_vec_3 : list, optional
            Modulation vectors. The default is [0,0,0].
        max_order : int, optional
            Maximum order greater than zero for satellites. The default is 0.
        cross_terms : bool, optional
            Include modulation cross terms. The default is False.

        """

        Rs = self.get_all_goniometer_matrices(data_ws)

        for R in Rs:
            self.set_goniometer(peaks_ws, R)

            self.predict_modulated_peaks(
                peaks_ws,
                centering,
                d_min,
                lamda_min,
                lamda_max,
                mod_vec_1,
                mod_vec_2,
                mod_vec_3,
                max_order,
                cross_terms,
            )

            self.remove_duplicate_peaks(peaks_ws)

    def sort_peaks_by_hkl(self, peaks):
        """
        Sort peaks table by descending hkl values.

        Parameters
        ----------
        peaks : str
            Name of peaks table.

        """

        columns = ["l", "k", "h"]

        for col in columns:
            SortPeaksWorkspace(
                InputWorkspace=peaks,
                ColumnNameToSortBy=col,
                SortAscending=False,
                OutputWorkspace=peaks,
            )

    def sort_peaks_by_d(self, peaks):
        """
        Sort peaks table by descending d-spacing.

        Parameters
        ----------
        peaks : str
            Name of peaks table.

        """

        SortPeaksWorkspace(
            InputWorkspace=peaks,
            ColumnNameToSortBy="DSpacing",
            SortAscending=False,
            OutputWorkspace=peaks,
        )

    def sort_peaks_by_bank(self, peaks):
        """
        Sort peaks table by ascending bank number

        Parameters
        ----------
        peaks : str
            Name of peaks table.

        """

        SortPeaksWorkspace(
            InputWorkspace=peaks,
            ColumnNameToSortBy="BankName",
            SortAscending=True,
            OutputWorkspace=peaks,
        )

        for i, peak in enumerate(mtd[peaks]):
            peak.setPeakNumber(i)

    def remove_duplicate_peaks(self, peaks):
        """
        Omit duplicate peaks from different based on indexing.
        Table will be sorted.

        Parameters
        ----------
        peaks : str
            Name of peaks table.

        """

        self.sort_peaks_by_hkl(peaks)

        for no in range(mtd[peaks].getNumberPeaks() - 1, 0, -1):
            if (
                mtd[peaks].getPeak(no).getHKL()
                - mtd[peaks].getPeak(no - 1).getHKL()
            ).norm2() == 0:
                mtd[peaks].getPeak(no).setRunNumber(-1)

        FilterPeaks(
            InputWorkspace=peaks,
            OutputWorkspace=peaks,
            FilterVariable="RunNumber",
            FilterValue=-1,
            Operator="!=",
        )

    def get_all_goniometer_matrices(self, ws):
        """
        Extract all goniometer matrices.

        Parameters
        ----------
        ws : str
            Name of MD or matrix workspace with goniometer(s).

        Returns
        -------
        Rs: list
            Goniometer matrices.

        """

        Rs = []

        # an MD workspace has experiment infos, a matrix workspace one run
        if hasattr(mtd[ws], "getNumExperimentInfo"):
            runs = [
                mtd[ws].getExperimentInfo(ei).run()
                for ei in range(mtd[ws].getNumExperimentInfo())
            ]
        else:
            runs = [mtd[ws].run()]

        for run in runs:
            n_gon = run.getNumGoniometers()

            Rs += [run.getGoniometer(i).getR() for i in range(n_gon)]

        return np.array(Rs)

    def get_bank_names(self, peaks):
        """
        Obtain the bank names.

        Parameters
        ----------
        peaks : str
            Name of peaks table.

        Returns
        -------
        banks : str
            Unique bank names.

        """

        return np.unique(mtd[peaks].column("BankName")).tolist()

    def renumber_runs_by_index(self, ws, peaks):
        """
        Re-label the runs by index based on goniometer setting.

        Parameters
        ----------
        ws : str
            Name of workspace with goniometer indexing.
        peaks : str
            Name of peaks table.

        """

        Rs = self.get_all_goniometer_matrices(ws)

        for no in range(mtd[peaks].getNumberPeaks()):
            peak = mtd[peaks].getPeak(no)

            R = peak.getGoniometerMatrix()

            ind = np.isclose(Rs, R).all(axis=(1, 2))
            i = -1 if not np.any(ind) else ind.tolist().index(True)

            peak.setRunNumber(i + 1)

    def stash_run_number(self, peaks):
        """
        Park the run number in bin count ahead of a temporary renumbering.

        Parameters
        ----------
        peaks : str
            Name of peaks table.

        """

        for peak in mtd[peaks]:
            peak.setBinCount(peak.getRunNumber())

    def restore_run_number(self, peaks):
        """
        Restore the run number stashed in bin count.

        Parameters
        ----------
        peaks : str
            Name of peaks table.

        """

        for peak in mtd[peaks]:
            peak.setRunNumber(int(peak.getBinCount()))

    def load_peaks(self, filename, peaks):
        """
        Load peaks file.

        Parameters
        ----------
        filename : str
            Name of peaks file with extension .nxs.
        peaks : str
            Name of peaks table.

        """

        LoadNexus(Filename=filename, OutputWorkspace=peaks)

    def save_peaks(self, filename, peaks):
        """
        Save peaks file.

        Parameters
        ----------
        filename : str
            Name of peaks file with extension .nxs.
        peaks : str
            Name of peaks table.

        """

        SaveNexus(Filename=filename, InputWorkspace=peaks)

    def save_hkl_cw(self, filename, peaks):
        """
        Save peaks in SHELXL CW format sorted by d-spacing.

        Parameters
        ----------
        filename : str
            Name of output file with extension .hkl.
        peaks : str
            Name of peaks table.

        """

        SaveHKLCW(Workspace=peaks, OutputFile=filename)

    def convert_peaks(self, peaks):
        """
        Remove instrument from peaks.

        Parameters
        ----------
        peaks : str
            Name of peaks table.

        """

        ConvertPeaksWorkspace(PeakWorkspace=peaks, OutputWorkspace=peaks)

        for i in range(mtd[peaks].getNumberPeaks()):
            mtd[peaks].getPeak(i).setPeakShape(NoShape())

    def combine_peaks(self, peaks, merge):
        """
        Merge two peaks workspaces into one.

        Parameters
        ----------
        peaks : str
            Name of peaks table to be added.
        merge : str
            Name of peaks table to be accumulated.

        """

        if not mtd.doesExist(merge):
            CloneWorkspace(InputWorkspace=peaks, OutputWorkspace=merge)

        else:
            CombinePeaksWorkspaces(
                LHSWorkspace=merge, RHSWorkspace=peaks, OutputWorkspace=merge
            )

            merge_run = mtd[merge].run()
            peaks_run = mtd[peaks].run()

            for key in diagnostic_keys:
                log = "peaks_{}".format(key)
                if peaks_run.hasProperty(log) and merge_run.hasProperty(log):
                    peaks_log = peaks_run.getLogData(log).value
                    peaks_list = np.array(peaks_log).tolist()
                    merge_log = merge_run.getLogData(log).value
                    merge_list = np.array(merge_log).tolist()
                    merge_run[log] = merge_list + peaks_list

    def delete_peaks(self, peaks):
        """
        Remove peaks.

        Parameters
        ----------
        peaks : str
            Name of peaks table to be added.

        """

        if mtd.doesExist(peaks):
            DeleteWorkspace(Workspace=peaks)

    def remove_weak_peaks(self, peaks, sig_noise=3):
        """
        Filter out weak peaks based on signal-to-noise ratio.

        Parameters
        ----------
        peaks : str
            Name of peaks table.
        sig_noise : float, optional
            Minimum signal-to-noise ratio. The default is 3.

        """

        if sig_noise is None:
            intens_sig = np.array(mtd[peaks].column("Intens/SigInt"))
            med = np.nanmedian(intens_sig)
            mad = np.nanmedian(np.abs(intens_sig - med))
            sig_noise = np.max([med - 1.4826 * mad, 3])

        FilterPeaks(
            InputWorkspace=peaks,
            OutputWorkspace=peaks,
            FilterVariable="Signal/Noise",
            FilterValue=sig_noise,
            Operator=">",
            Criterion="!=",
            BankName="None",
        )

    def update_scale_factor(self, peaks, value):
        """
        Update counting statistic refrence value for normalization

        Parameters
        ----------
        value: float
            Monitor count or proton charge

        """

        for i in range(mtd[peaks].getNumberPeaks()):
            mtd[peaks].getPeak(i).setMonitorCount(value)
            mtd[peaks].getPeak(i).setBinCount(value)

    def remove_peaks_by_d_tolerance(self, peaks, tol=0.05):
        """
        Filter out peaks based on d-spacing tolerance.

        Parameters
        ----------
        peaks : str
            Name of peaks table.
        tol : float, optional
            d-spacing tolerance. The default is 0.05.

        """

        if HasUB(Workspace=peaks):
            ol = mtd[peaks].sample().getOrientedLattice()

            for no in range(mtd[peaks].getNumberPeaks()):
                peak = mtd[peaks].getPeak(no)
                d = peak.getDspacing()
                d0 = ol.d(*peak.peak.getHKL())
                if np.abs(d / d0 - 1) < tol:
                    peak.setRunNumber(-1)

            FilterPeaks(
                InputWorkspace=peaks,
                OutputWorkspace=peaks,
                FilterVariable="RunNumber",
                FilterValue=-1,
                Operator="!=",
            )

    def copy_shaped_peaks(self, peaks, shaped):
        """
        Copy only the peaks that have an ellipsoidal shape.

        Parameters
        ----------
        peaks : str
            Name of peaks table.
        shaped : str
            Name of the copy.

        Returns
        -------
        n : int
            Number of peaks copied.

        """

        CloneWorkspace(InputWorkspace=peaks, OutputWorkspace=shaped)

        unshaped = [
            i
            for i, peak in enumerate(mtd[shaped])
            if peak.getPeakShape().shapeName() != "ellipsoid"
        ]
        if unshaped:
            mtd[shaped].removePeaks(unshaped)

        return mtd[shaped].getNumberPeaks()

    def copy_peak_subset(self, peaks, subset, indices):
        """
        Copy only some of the peaks, in their order.

        Parameters
        ----------
        peaks : str
            Name of peaks table.
        subset : str
            Name of the copy.
        indices : list of int
            Peaks to keep.

        Returns
        -------
        n : int
            Number of peaks copied.

        """

        CloneWorkspace(InputWorkspace=peaks, OutputWorkspace=subset)

        keep = set(indices)
        drop = [
            i for i in range(mtd[subset].getNumberPeaks()) if i not in keep
        ]
        if drop:
            mtd[subset].removePeaks(drop)

        return mtd[subset].getNumberPeaks()

    def squared_structure_factors(self, peaks, space_group, scatterers, twins):
        """
        Each peak's squared structure factor from a structure on the peaks'
        lattice, averaged over twin domains. Satellites and unindexed peaks
        are taken as absent.

        Parameters
        ----------
        peaks : str
            Name of peaks table.
        space_group : str
            Space group symbol.
        scatterers : list of str
            Each site as "atom x y z occupancy U_iso".
        twins : list of 3x3 arrays
            Twin laws, mapping each peak's hkl to a domain's, the identity
            included.

        Returns
        -------
        F2 : ndarray or None
            Squared structure factor of each peak; None if the structure is
            not valid.

        """

        ws = mtd[peaks]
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

        try:
            structure = CrystalStructure(
                cell, space_group, "; ".join(scatterers)
            )
            generator = ReflectionGenerator(structure)
        except (RuntimeError, ValueError) as e:
            print("Structure factors not used: {}".format(e))
            return None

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

    def remove_unindexed_peaks(self, peaks):
        """
        Filter out unindexes peaks.

        Parameters
        ----------
        peaks : str
            Name of peaks table.

        """

        FilterPeaks(
            InputWorkspace=peaks,
            OutputWorkspace=peaks,
            FilterVariable="h^2+k^2+l^2",
            FilterValue=0,
            Operator=">",
            Criterion="!=",
            BankName="None",
        )

    def create_peaks(self, ws, peaks, lean=False):
        """
        Create a new peaks table.

        ws : str
            Name of workspace.
        peaks : str
            Name of peaks table.

        """

        CreatePeaksWorkspace(
            InstrumentWorkspace=ws if not lean else None,
            NumberOfPeaks=0,
            OutputWorkspace=peaks,
            OutputType="Peak" if not lean else "LeanElasticPeak",
        )

        CopySample(
            InputWorkspace=ws,
            OutputWorkspace=peaks,
            CopyName=False,
            CopyMaterial=False,
            CopyEnvironment=False,
            CopyShape=False,
        )

        if hasattr(mtd[ws], "sample"):
            ol = mtd[ws].sample().getOrientedLattice()
        else:
            for i in range(mtd[ws].getNumExperimentInfo()):
                ol = mtd[ws].getExperimentInfo(i).sample().getOrientedLattice()

        mod_vec_1 = V3D(*ol.getModVec(0))
        mod_vec_2 = V3D(*ol.getModVec(1))
        mod_vec_3 = V3D(*ol.getModVec(2))
        max_order = ol.getMaxOrder()

        ol = mtd[peaks].sample().getOrientedLattice()
        ol.setMaxOrder(max_order)
        ol.setModVec1(mod_vec_1)
        ol.setModVec2(mod_vec_2)
        ol.setModVec3(mod_vec_3)

    def add_peak(self, peaks, hkl):
        """
        Add a peak to an existing table.

        Parameters
        ----------
        peaks : str
            Name of peaks table.
        hkl : list
            Miller index.

        """

        AddPeakHKL(Workspace=peaks, HKL=hkl)

    def set_goniometer(self, peaks, R):
        """
        Update the goniometer on the run.

        Parameters
        ----------
        peaks : str
            Name of peaks table.
        R : 2d-array
            Goniometer matrix.

        """

        mtd[peaks].run().getGoniometer().setR(R)

    def get_peaks_name(self, peaks):
        """
        Name of peaks.

        Returns
        -------
        name : str
            Readable name of peaks.

        """

        peak = mtd[peaks].getPeak(0)

        run = peak.getRunNumber()

        name = "peaks_run#{}"
        return name.format(run)

    def filter_unique_hkl(self, peaks, unique_peaks):
        """
        Keep one representative per unique (h,k,l,m,n,p) group.

        The representative is the peak whose wavelength is closest to the
        median wavelength of the group (middle-wavelength observation).

        Parameters
        ----------
        peaks : str
            Name of input peaks table.
        unique_peaks : str
            Name of output peaks table with one peak per unique Miller index.

        """

        n_peak = mtd[peaks].getNumberPeaks()

        groups = {}
        for i in range(n_peak):
            pk = mtd[peaks].getPeak(i)
            h, k, l = [int(v) for v in pk.getIntHKL()]
            m, n, p = [int(v) for v in pk.getIntMNP()]
            key = (h, k, l, m, n, p)
            if key not in groups:
                groups[key] = []
            groups[key].append((i, pk.getWavelength()))

        keep = set()
        for entries in groups.values():
            entries.sort(key=lambda x: x[1])
            mid = entries[len(entries) // 2]
            keep.add(mid[0])

        CloneWorkspace(InputWorkspace=peaks, OutputWorkspace=unique_peaks)

        to_remove = sorted(
            [i for i in range(n_peak) if i not in keep], reverse=True
        )
        for i in to_remove:
            mtd[unique_peaks].removePeak(i)


class PeakModel:
    def __init__(self, peaks):
        self.peaks = peaks

    def get_number_peaks(self):
        """
        Total number of peaks in the table.

        Returns
        -------
        n : int
            Number of peaks

        """

        return mtd[self.peaks].getNumberPeaks()

    def get_UB(self):
        """
        UB matrix.

        Returns
        -------
        UB : 2d-array, 3x3
            UB-matrix

        """

        return mtd[self.peaks].sample().getOrientedLattice().getUB().copy()

    def get_peak_intensity(self, no):
        """
        Obtain the peak intensity.

        Parameters
        ----------
        no : int
            Peak index number.

        Returns
        -------
        intens : float
            Intensity.
        sig : float
            Uncertainty.

        """

        intens = mtd[self.peaks].getPeak(no).getIntensity()
        sig = mtd[self.peaks].getPeak(no).getSigmaIntensity()

        return intens, sig

    def set_peak_intensity(self, no, intens, sig):
        """
        Update the peak intensity.

        Parameters
        ----------
        no : int
            Peak index number.
        intens : float
            Intensity.
        sig : float
            Uncertainty.

        """

        mtd[self.peaks].getPeak(no).setIntensity(intens)
        mtd[self.peaks].getPeak(no).setSigmaIntensity(sig)

    def get_wavelength(self, no):
        """
        Wavelength of the peak.

        Parameters
        ----------
        no : int
            Peak index number.

        Returns
        -------
        lamda : float
            Wavelength in angstroms.

        """

        peak = mtd[self.peaks].getPeak(no)

        return peak.getWavelength()

    def set_wavelength(self, no, lamda):
        """
        Update the wavelength of the peak.

        Parameters
        ----------
        no : int
            Peak index number.
        lamda : float
            Wavelength in angstroms.

        """

        peak = mtd[self.peaks].getPeak(no)

        peak.setWavelength(lamda)

    def get_sample_Q(self, no):
        """
        Scattering vector in Q sample coordinates.

        Parameters
        ----------
        no : int
            Peak index number.

        Returns
        -------
        Q : list
            Scattering Q-vector.

        """

        peak = mtd[self.peaks].getPeak(no)

        return peak.getQSampleFrame()

    def get_signal_to_noise(self, no):
        """
        Intensity to uncertainty ratio.

        Parameters
        ----------
        no : int
            Peak index number.

        Returns
        -------
        I_sig : float
            Signal-noise ratio.

        """

        peak = mtd[self.peaks].getPeak(no)

        return peak.getIntensityOverSigma()

    def get_angles(self, no):
        """
        Scattering and azimuthal angle of the peak.

        Parameters
        ----------
        no : int
            Peak index number.

        Returns
        -------
        two_theta : float
            Scattering (polar) angle in degrees.
        az_phi : float
            Azimuthal angle in degrees.

        """

        peak = mtd[self.peaks].getPeak(no)

        two_theta = np.rad2deg(peak.getScattering())
        az_phi = np.rad2deg(peak.getAzimuthal())

        return two_theta, az_phi

    def get_goniometer_matrix(self, no):
        """
        Goniometer matrix of the peak.

        Parameters
        ----------
        no : int
            Peak index number.

        Returns
        -------
        R : 2d-array
            Rotation matrix.

        """

        peak = mtd[self.peaks].getPeak(no)

        return peak.getGoniometerMatrix()

    def get_lab_Q(self, no):
        """
        Momentum transfer of the peak in the lab frame.

        Parameters
        ----------
        no : int
            Peak index number.

        Returns
        -------
        Q : 1d-array
            Q-lab vector.

        """

        return np.array(mtd[self.peaks].getPeak(no).getQLabFrame())

    def get_projection_matrix(self, no):
        two_theta, az_phi = self.get_angles(no)

        two_theta = np.deg2rad(two_theta)
        az_phi = np.deg2rad(az_phi)

        kf_hat = np.array(
            [
                np.sin(two_theta) * np.cos(az_phi),
                np.sin(two_theta) * np.sin(az_phi),
                np.cos(two_theta),
            ]
        )

        ki_hat = np.array([0, 0, 1])

        n = kf_hat - ki_hat
        n /= np.linalg.norm(n)

        R = self.get_goniometer_matrix(no)

        if (R @ n) @ n < 0:
            n *= -1

        u = np.cross(ki_hat, kf_hat)
        u /= np.linalg.norm(u)

        v = np.cross(n, u)
        v /= np.linalg.norm(v)

        return (R.T @ n).tolist(), (R.T @ u).tolist(), (R.T @ v).tolist()

    def get_projection_peak_origin(self, no):
        projections = self.get_projection_matrix(no)

        UB = self.get_UB()

        W = np.column_stack(projections)
        Q = 2 * np.pi * W.T @ UB @ self.get_hkl(no)

        Wp = np.linalg.inv(W.T @ (2 * np.pi * UB)).T

        return Wp.tolist(), Q.tolist()

    def get_goniometer_angles(self, no):
        """
        Goniometer Euler angles of the peak.

        Parameters
        ----------
        no : int
            Peak index number.

        Returns
        -------
        angles : list
            Euler angles (YZY convention) in degrees.

        """

        peak = mtd[self.peaks].getPeak(no)
        gon = mtd[self.peaks].run().getGoniometer()

        R = peak.getGoniometerMatrix()
        gon.setR(R)

        return list(gon.getEulerAngles())

    def add_diagnostic_info(self, no, info):
        """
        Log diagnostic info.

        Parameters
        ----------
        no : int
            Peak index number.
        info : dict
            Mapping of diagnostic key → scalar value.  Keys must be a subset
            of ``diagnostic_keys`` (positional run/hkl keys are filled from
            the peak itself and must not appear in *info*).

        """

        peak = mtd[self.peaks].getPeak(no)

        run = int(peak.getRunNumber())
        h, k, l = [int(val) for val in peak.getIntHKL()]
        m, n, p = [int(val) for val in peak.getIntMNP()]

        positional = {
            "run": run,
            "h": h,
            "k": k,
            "l": l,
            "m": m,
            "n": n,
            "p": p,
        }
        combined = {**positional, **info}

        run_info = mtd[self.peaks].run()
        run_info_keys = run_info.keys()

        for key in diagnostic_keys:
            val = combined.get(key)
            if val is None:
                continue
            log = "peaks_{}".format(key)
            if log not in run_info_keys:
                items = [val]
            else:
                items = np.array(run_info.getLogData(log).value).tolist()
                items.append(val)
                items = np.array(items).tolist()
            run_info[log] = items

    def get_peak_name(self, no, merge=False, d=None):
        """
        Name of peak.

        Parameters
        ----------
        no : int
            Peak index number.
        d : float, optional
            D-spacing to use in the name.  When provided the lattice lookup
            is skipped, so the name is stable even after UB refinement.

        Returns
        -------
        name : str
            Readable name of peak.

        """

        peak = mtd[self.peaks].getPeak(no)

        run = peak.getRunNumber()
        hkl = [int(val) for val in peak.getIntHKL()]
        mnp = [int(val) for val in peak.getIntMNP()]
        lamda = peak.getWavelength()

        if d is None and HasUB(Workspace=self.peaks):
            ol = mtd[self.peaks].sample().getOrientedLattice()
            mod_1 = ol.getModVec(0)
            mod_2 = ol.getModVec(1)
            mod_3 = ol.getModVec(2)
            h, k, l, m, n, p = *hkl, *mnp
            dh, dk, dl = (
                m * np.array(mod_1) + n * np.array(mod_2) + p * np.array(mod_3)
            )
            d = ol.d(V3D(h + dh, k + dk, l + dl))
        elif d is None:
            d = peak.getDSpacing()

        if not merge:
            name = (
                "peak_d={:.4f}_({:d},{:d},{:d})"
                + "_({:d},{:d},{:d})/lambda={:.4f}_run#{:d}"
            )
            return name.format(d, *hkl, *mnp, lamda, run)
        else:
            name = "peak_d={:.4f}_({:d},{:d},{:d})_({:d},{:d},{:d})"
            return name.format(d, *hkl, *mnp)

    def get_d_from_ub(self, no):
        """
        D-spacing from current oriented lattice for the given peak.

        Parameters
        ----------
        no : int
            Peak index number.

        Returns
        -------
        d : float
            D-spacing in Angstroms.

        """

        peak = mtd[self.peaks].getPeak(no)
        hkl = [int(val) for val in peak.getIntHKL()]
        mnp = [int(val) for val in peak.getIntMNP()]
        if HasUB(Workspace=self.peaks):
            ol = mtd[self.peaks].sample().getOrientedLattice()
            mod_1 = ol.getModVec(0)
            mod_2 = ol.getModVec(1)
            mod_3 = ol.getModVec(2)
            h, k, l, m, n, p = *hkl, *mnp
            dh, dk, dl = (
                m * np.array(mod_1) + n * np.array(mod_2) + p * np.array(mod_3)
            )
            return ol.d(V3D(h + dh, k + dk, l + dl))
        else:
            return peak.getDSpacing()

    def get_hkl(self, no):
        """
        Miller indices.

        Parameters
        ----------
        no : int
            Peak index number.

        Returns
        -------
        hkl : list
            Components of Miller indices.

        """

        peak = mtd[self.peaks].getPeak(no)
        return list(peak.getHKL())

    def get_hklmnp(self, no):
        """
        Miller indices.

        Parameters
        ----------
        no : int
            Peak index number.

        Returns
        -------
        hklmnp : tuple
            Components of Miller indices.

        """

        peak = mtd[self.peaks].getPeak(no)
        hkl = np.array(peak.getIntHKL()).astype(int).tolist()
        mnp = np.array(peak.getIntMNP()).astype(int).tolist()
        return tuple(hkl + mnp)

    def set_hklmnp(self, no, hklmnp):
        """
        Update Miller indices.

        Parameters
        ----------
        no : int
            Peak index number.
        hklmnp : list
            Components of Miller indices.

        """

        h, k, l, m, n, p = hklmnp

        peak = mtd[self.peaks].getPeak(no)
        peak.setIntHKL(V3D(h, k, l))
        peak.setIntMNP(V3D(m, n, p))

    def get_peak_shape(self, no, r_cut=np.inf):
        """
        Obtain the peak shape parameters.

        Parameters
        ----------
        no : int
            Peak index number.

        Returns
        -------
        c0, c1, c2 : float
            Peak center.
        r0, r1, r2 : float
            Principal radii.
        v0, v1, v2 : list
            Principal axis directions.

        """

        Q0, Q1, Q2 = mtd[self.peaks].getPeak(no).getQSampleFrame()

        shape = mtd[self.peaks].getPeak(no).getPeakShape()

        c0, c1, c2 = Q0, Q1, Q2

        r0 = r1 = r2 = r_cut

        v0, v1, v2 = np.eye(3).tolist()

        if shape.shapeName() == "ellipsoid":
            try:
                shape = eval(shape.toJSON())
            except:
                shape = None

            if shape is not None:
                c0 = Q0 + shape["translation0"]
                c1 = Q1 + shape["translation1"]
                c2 = Q2 + shape["translation2"]

                v0 = [float(val) for val in shape["direction0"].split(" ")]
                v1 = [float(val) for val in shape["direction1"].split(" ")]
                v2 = [float(val) for val in shape["direction2"].split(" ")]

                # direction0/1/2 round-tripped through PeakShapeEllipsoid's
                # string-based JSON serialization, which can leave them not
                # quite unit length or not quite mutually orthogonal --
                # project onto the nearest proper rotation (orthogonal
                # Procrustes solution) rather than just sign-fixing, so
                # column_stack([v0,v1,v2]) is a true rotation matrix (this
                # is what downstream volume-preservation checks rely on).
                V = np.column_stack([v0, v1, v2])
                U, _, Vt = np.linalg.svd(V)
                V = U @ Vt

                if np.linalg.det(V) < 0:
                    V[:, -1] *= -1

                v0, v1, v2 = (
                    V[:, 0].tolist(),
                    V[:, 1].tolist(),
                    V[:, 2].tolist(),
                )

                r0 = shape["radius0"]
                r1 = shape["radius1"]
                r2 = shape["radius2"]

                r0 = r0 if r0 < r_cut else r_cut
                r1 = r1 if r1 < r_cut else r_cut
                r2 = r2 if r2 < r_cut else r_cut

        return c0, c1, c2, r0, r1, r2, v0, v1, v2

    def set_peak_center(self, no, c0, c1, c2):
        """
        Update the shape of the peak.

        Parameters
        ----------
        no : int
            Peak index number.
        c0, c1, c2 : float
            Peak center.
        """

        R = mtd[self.peaks].getPeak(no).getGoniometerMatrix()

        Q = np.array([c0, c1, c2])
        Qx, Qy, Qz = R @ Q

        if -4 * np.pi * Qz / np.linalg.norm(Q) ** 2 > 0:
            pk = mtd[self.peaks].getPeak(no)
            # with a distance the detector position is placed along the new
            # direction instead of ray-traced, which would snap Q to the
            # nearest pixel and undo much of a sub-pixel re-centering
            L2 = pk.getL2()
            try:
                if np.isfinite(L2) and L2 > 0:
                    pk.setQSampleFrame(V3D(c0, c1, c2), L2)
                else:
                    pk.setQSampleFrame(V3D(c0, c1, c2))
            except Exception as e:
                print("Exception re-centering: {}".format(e))
                return False
            return True
        else:
            return False

    def clear_peak_shape(self, no):
        """
        Remove the shape of the peak.

        Parameters
        ----------
        no : int
            Peak index number.

        """

        mtd[self.peaks].getPeak(no).setPeakShape(NoShape())

    def set_peak_shape(self, no, c0, c1, c2, r0, r1, r2, v0, v1, v2):
        """
        Update the shape of the peak.

        Parameters
        ----------
        no : int
            Peak index number.
        c0, c1, c2 : float
            Peak center.
        r0, r1, r2 : float
            Principal radii.
        v0, v1, v2 : list
            Principal axis directions.

        """

        radii = [r0, r1, r2]

        valid = self.set_peak_center(no, c0, c1, c2)

        if not valid:
            print(self.get_peak_name(no))

        shape = PeakShapeEllipsoid(
            [V3D(*v0), V3D(*v1), V3D(*v2)], radii, radii, radii
        )

        mtd[self.peaks].getPeak(no).setPeakShape(shape)

    def get_detector_id(self, no):
        """
        Obtain the peak detector id number.

        Parameters
        ----------
        no : int
            Peak index number.

        Returns
        -------
        det_id : int
            Detector number.

        """

        return mtd[self.peaks].getPeak(no).getDetectorID()

    def get_d_spacing(self, no):
        """
        Obtain the peak d-spacing.

        Parameters
        ----------
        no : int
            Peak index number.

        Returns
        -------
        d : float
            Interplanar spacing.

        """

        return mtd[self.peaks].getPeak(no).getDSpacing()

    def set_scale_factor(self, no, scale):
        """
        update the peak normalization scale factor.

        Parameters
        ----------
        no : int
            Peak index number.
        scale : float
            Peak scale factor

        """

        mtd[self.peaks].getPeak(no).setBinCount(scale)
        mtd[self.peaks].getPeak(no).setMonitorCount(scale)

    def get_bank_name(self, no):
        """
        Obtain the bank name.

        Parameters
        ----------
        no : int
            Peak index number.

        Returns
        -------
        bank : str
            Bank name.

        """

        return mtd[self.peaks].column("BankName")[no]
