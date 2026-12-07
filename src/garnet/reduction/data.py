import os
import re
import itertools
from concurrent.futures import ProcessPoolExecutor

import h5py
import numpy as np
import scipy.optimize

from mantid.simpleapi import (
    Load,
    LoadNexus,
    SaveNexus,
    LoadEventNexus,
    LoadParameterFile,
    LoadIsawDetCal,
    LoadNexusLogs,
    CreateSampleWorkspace,
    Rebin,
    RebinToWorkspace,
    ApplyCalibration,
    Multiply,
    Minus,
    Divide,
    Plus,
    PreprocessDetectorsToMD,
    ExtractMonitors,
    LoadMask,
    ExtractMask,
    MaskDetectors,
    MaskDetectorsIf,
    MaskBTP,
    SetInstrumentParameter,
    SetGoniometer,
    LoadSampleShape,
    SetSample,
    MonteCarloAbsorption,
    LoadWANDSCD,
    HB3AAdjustSampleNorm,
    CorelliCrossCorrelate,
    NormaliseByCurrent,
    GroupDetectors,
    CompressEvents,
    CreateGroupingWorkspace,
    LoadEmptyInstrument,
    CopyInstrumentParameters,
    ConvertToMD,
    ConvertHFIRSCDtoMDE,
    ReplicateMD,
    BinMD,
    SliceMD,
    DivideMD,
    MDNorm,
    ConvertWANDSCDtoQ,
    ConvertQtoHKLMDHisto,
    ConvertUnits,
    CropWorkspaceForMDNorm,
    CropToComponent,
    RecalculateTrajectoriesExtents,
    ClearUB,
    LoadIsawUB,
    SaveIsawUB,
    CloneWorkspace,
    PlusMD,
    MinusMD,
    SaveMD,
    LoadMD,
    CreateMDHistoWorkspace,
    CreateSingleValuedWorkspace,
    AddSampleLog,
    RemoveLogs,
    ConvertToHistogram,
    ConvertToEventWorkspace,
    GenerateEventsFilter,
    FilterEvents,
    CopySample,
    DeleteWorkspace,
    DeleteWorkspaces,
    RenameWorkspace,
    MergeMD,
    MergeMDFiles,
    mtd,
)

from mantid.kernel import FloatTimeSeriesProperty

from mantid import config

from garnet.utilities.goniometer import (
    setup_goniometer_calibration,
    correct_goniometer,
)

config["Q.convention"] = "Crystallography"


def _read_signal_error_squared(filename):
    """
    Read the signal and error-squared arrays directly from a saved
    MDHistoWorkspace nexus file with h5py, bypassing LoadMD.

    SaveMD stores these arrays with their axes reversed relative to the
    workspace's own getSignalArray/getErrorSquaredArray order, so the
    arrays are transposed back before being returned.

    Parameters
    ----------
    filename : str
        Nexus filename to read the histogram arrays from.

    Returns
    -------
    signal : array
        Data signal.
    error_sq : array
        Squared data uncertainties.

    """

    with h5py.File(filename, "r") as f:
        group = f["MDHistoWorkspace"]["data"]
        signal = np.asarray(group["signal"]).T
        error_sq = np.asarray(group["errors_squared"]).T

    return signal, error_sq


def _read_index_logs(filename):
    """
    Read per-index numeric sample logs ("log_<n>") directly from a saved
    MDHistoWorkspace nexus file with h5py, bypassing LoadMD.

    combine_splits tags each contributing run's bin index with its own
    "log_<n>" sample log. Only the first file of a parallel combine is
    loaded through Mantid (see combine_histogram_files) -- these logs must
    be read back out of every other file directly so they aren't silently
    dropped from the merged result.

    Parameters
    ----------
    filename : str
        Nexus filename to read the logs from.

    Returns
    -------
    logs : dict
        Mapping of log name to (value, units).

    """

    logs = {}
    with h5py.File(filename, "r") as f:
        group = f.get("MDHistoWorkspace/experiment0/logs")
        if group is not None:
            for name in group:
                if re.fullmatch(r"log_\d+", name):
                    value = np.asarray(group[name]["value"]).item()
                    units = group[name]["value"].attrs.get("units", "")
                    logs[name] = (value, units)

    return logs


def DataModel(instrument_config):
    if type(instrument_config["Wavelength"]) is list:
        return LaueData(instrument_config)
    else:
        return MonochromaticData(instrument_config)


class BaseDataModel:
    def __init__(self, instrument_config):
        self.elastic = None
        self.grouping = None
        self.custom_path = False

        self.instrument_config = instrument_config
        self.instrument = self.instrument_config["FancyName"]

        facility = self.instrument_config["Facility"]
        name = self.instrument_config["Name"]
        iptspath = "IPTS-{}"
        rawfile = self.instrument_config["RawFile"]

        raw_file_path = os.path.join("/", facility, name, iptspath, rawfile)

        self.raw_file_path = raw_file_path

        self.gon_axis = 6 * [None]
        gon = self.instrument_config.get("Goniometer")
        gon_axis_names = self.instrument_config.get("GoniometerAxisNames")
        if gon_axis_names is None:
            gon_axis_names = list(gon.keys())
        axes = list(gon.items())

        gon_ind = 0
        for i, name in enumerate(gon_axis_names):
            axis = axes[i][1]
            if name is not None:
                self.gon_axis[gon_ind] = ",".join(5 * ["{}"]).format(
                    name, *axis
                )
                gon_ind += 1

        self.gon_axis_logs = gon_axis_names

        wl = instrument_config["Wavelength"]

        self.update_wavelength(wl)

        self.ref_inst = self.instrument_config["InstrumentName"]

        self.dt = np.deg2rad(instrument_config["DeltaTheta"])

        grouping = self.grouping if self.grouping is not None else "1x1"

        scale = int(grouping.split("x")[0])

        self.dt *= scale

        CreateSingleValuedWorkspace(
            OutputWorkspace="unity", DataValue=1, ErrorValue=1
        )

    def get_counting_rate(self):
        return 1

    def update_wavelength(self, wl):
        self.wavelength_band = (
            wl if type(wl) is list else [0.98 * wl, 1.02 * wl]
        )
        self.wavelength = np.mean(wl) if type(wl) is list else wl

        self.k_min = 2 * np.pi / np.max(self.wavelength_band)
        self.k_max = 2 * np.pi / np.min(self.wavelength_band)

    def workspace_exists(self, ws):
        return ws if mtd.doesExist(ws) else None

    def clear_workspaces(self):
        """
        Remove every workspace.

        """

        mtd.clear()

    def update_raw_path(self, plan):
        """
        Set additional parameters for data file.

        Parameters
        ----------
        plan : dict
            Reduction plan.

        """

        instrument = plan["Instrument"]

        wl = plan.get("Wavelength")
        if wl is not None:
            self.update_wavelength(wl)

        self.elastic = None
        self.time_offset = None
        self.grouping = None

        IPTS = plan["IPTS"]

        if plan.get("RawFile") is not None:
            self.raw_file_path = plan["RawFile"]
            self.custom_path = True

        raw_path = os.path.dirname(self.raw_file_path)
        raw_file = os.path.basename(self.raw_file_path)

        if instrument == "DEMAND":
            exp = plan["Experiment"]
            raw_file = raw_file.format(exp, "{:04}")
        elif instrument == "CORELLI":
            self.elastic = plan.get("Elastic")
            self.time_offset = plan.get("TimeOffset")
            if self.elastic == True and self.time_offset is None:
                raw_path = raw_path.replace("nexus", "shared/autoreduce")
                raw_file = raw_file.replace(".nxs.h5", "_elastic.nxs")

        if plan.get("Grouping") is not None:
            grouping = plan["Grouping"]
            self.grouping = grouping if grouping != "1x1" else None

        preprocessed = self.time_offset is None and (
            self.elastic or self.grouping is not None
        )

        if self.grouping is not None and self.time_offset is None:
            raw_path = raw_path.replace("nexus", "shared/autoreduce")
            raw_file = raw_file.replace(".nxs", ".lite.nxs")
            if self.elastic == True and self.time_offset is None:
                raw_file = raw_file.replace(".nxs", ".nxs.h5")

        self.raw_file_path = os.path.join(raw_path, raw_file)

        files = self.get_file_name_list(IPTS, plan["Runs"])

        if not os.path.exists(files[0]):
            raw_path = raw_path.replace("nexus", "data")
            raw_file = raw_file.replace(".nxs.h5", "_event.nxs")
            self.raw_file_path = os.path.join(raw_path, raw_file)
            files = self.get_file_name_list(IPTS, plan["Runs"])

        for file in files:
            assert os.path.exists(file), "Check file {}".format(file)

        if instrument != "DEMAND":
            if not preprocessed and not self.custom_path:
                LoadEventNexus(
                    Filename=files[0],
                    OutputWorkspace=self.instrument,
                    LoadNexusInstrumentXML=True,
                    # LoadLogs=False,
                )
            else:
                LoadNexus(Filename=files[0], OutputWorkspace=self.instrument)

            SetInstrumentParameter(
                Workspace=self.instrument,
                ParameterName="tube-gap",
                ParameterType="Number",
                Value="0.00065",
            )

            ExtractMonitors(
                InputWorkspace=self.instrument,
                DetectorWorkspace=self.instrument,
            )

            MaskDetectorsIf(
                InputWorkspace=self.instrument,
                Mode="DeselectIf",
                Operator="NotFinite",
                OutputWorkspace=self.instrument,
            )

            assert mtd[self.instrument].run().hasProperty("gd_prtn_chrg")

        else:
            LoadEmptyInstrument(
                Filename=plan.get("InstrumentDefinition"),
                InstrumentName=self.ref_inst,
                OutputWorkspace=self.instrument,
            )

        Rebin(
            InputWorkspace=self.instrument,
            OutputWorkspace=self.instrument,
            Params="0,16660,16660",
            PreserveEvents=False,
        )

        mtd[self.instrument] *= np.inf

    def combine_files(self, IPTS, process_map):
        """
        Combine runs together based on crystal orientation.

        """

        gon = self.instrument_config.get("Goniometer")
        gon_axis_names = self.instrument_config.get("GoniometerAxisNames")
        if gon_axis_names is None:
            gon_axis_names = list(gon.keys())

        gonio = ",".join(gon_axis_names)

        runs = list(process_map.keys())

        filenames = [self.file_names(IPTS, run) for run in runs]

        for filename in filenames:
            CreateSampleWorkspace(OutputWorkspace="logs")
            LoadNexusLogs(Workspace="logs", Filename=filename, AllowList=gonio)
            self.set_goniometer("logs")

    def load_clear_UB(self, filename, ws, run_number=None):
        """
        Load UB from file and replace.

        Parameters
        ----------
        filename : str
            Name of UB file with extension .mat.
        ws : str, optional
           Name of data.
        run_number : str, optional
            Run number to replace starred expression in filename.

        """

        ClearUB(Workspace=ws)
        LoadIsawUB(
            InputWorkspace=ws, Filename=filename.replace("*", str(run_number))
        )

    def save_UB(self, filename, ws):
        """
        Save UB to file.

        Parameters
        ----------
        filename : str
            Name of UB file with extension .mat.
        ws : str, optional
           Name of data.

        """

        SaveIsawUB(InputWorkspace=ws, Filename=filename)

    def get_file_name_list(self, IPTS, runs):
        """
        Complete list of file paths.

        Parameters
        ----------
        IPTS : int
            Proposal number.
        runs : list, int
            List of run number(s).

        Returns
        -------
        filenames : list
            List of filepaths.

        """

        if type(runs) is int:
            runs = [runs]

        filename = self.raw_file_path
        if not self.custom_path:
            return [filename.format(IPTS, run) for run in runs]
        else:
            return [filename.format(run) for run in runs]

    def file_names(self, IPTS, runs):
        """
        Complete file paths.

        Parameters
        ----------
        IPTS : int
            Proposal number.
        runs : list, int
            List of run number(s).

        Returns
        -------
        filenames : str
            Comma separated filepaths.

        """

        filenames = self.get_file_name_list(IPTS, runs)
        return ",".join(filenames)

    def get_hkl_limits(self, ws, d_min=None):
        """
        The minimum and maximum Q-values.

        Parameters
        ----------
        ws : str
            Name of workspace with an oriented lattice.
        d_min : float, optional
            Minimum d-spacing to bound hkl by instead of the instrument
            Q-coverage. The default is None.

        Returns
        -------
        hkl_min_vals: list
            Minumum hkl.
        hkl_max_vals: list
            Maximum hkl.

        """

        if hasattr(mtd[ws], "sample"):
            ol = mtd[ws].sample().getOrientedLattice()
        else:
            for i in range(mtd[ws].getNumExperimentInfo()):
                sample = mtd[ws].getExperimentInfo(i).sample()
                if sample.hasOrientedLattice():
                    ol = sample.getOrientedLattice()

        abcstar = np.array([ol.astar(), ol.bstar(), ol.cstar()])

        Q_max = 2 * np.pi / d_min if d_min is not None else self.Q_max

        hkl_max = Q_max / (2 * np.pi) / abcstar

        return (-hkl_max).tolist(), hkl_max.tolist()

    def get_min_max_values(self):
        """
        The minimum and maximum Q-values.

        Returns
        -------
        Q_min_vals: list
            Minumum Q.
        Q_max_vals: list
            Maximum Q.

        """

        return 3 * [-self.Q_max], 3 * [+self.Q_max]

    def set_goniometer(self, ws):
        """
        Set the goniomter motor angles

        Parameters
        ----------
        ws : str, optional
           Name of raw data.

        """

        SetGoniometer(
            Workspace=ws,
            Goniometers="None, Specify Individually",
            Axis0=self.gon_axis[0],
            Axis1=self.gon_axis[1],
            Axis2=self.gon_axis[2],
            Axis3=self.gon_axis[3],
            Axis4=self.gon_axis[4],
            Axis5=self.gon_axis[5],
            Average=self.laue,
        )

        if self.laue:
            self.R = mtd[ws].run().getGoniometer().getR().copy()

    def calculate_binning_from_bins(self, xmin, xmax, bins):
        """
        Determine the binning from the number of bins.

        Parameters
        ----------
        xmin : float
            Minimum bin center.
        xmax : float
            Maximum bin center.
        bins : int
            Number of bins.

        Returns
        -------
        min_edge : float
            Minimum bin edge.
        max_edge : float
            Maximum bin edge.
        step : float
            Bin step.

        """

        if bins > 1:
            step = (xmax - xmin) / (bins - 1)

            min_bin = xmin - 0.5 * step
            max_bin = xmax + 0.5 * step

            return min_bin, max_bin, step

        else:
            return xmin, xmax, xmax - xmin

    def calculate_binning_from_step(self, xmin, xmax, step):
        """
        Determine the binning from step size.

        Parameters
        ----------
        xmin : float
            Minimum bin center.
        xmax : float
            Maximum bin center.
        step : float
            Bin step.

        Returns
        -------
        min_edge : float
            Minimum bin edge.
        max_edge : float
            Maximum bin edge.
        bins : int
            Number of bins.

        """

        if step < xmax - xmin:
            bins = np.ceil((xmax - xmin) / step) + 1

            min_bin = xmin - 0.5 * step
            max_bin = xmax + 0.5 * step

            return min_bin, max_bin, int(bins)

        else:
            return xmin, xmax, 1

    def extract_bin_info(self, ws):
        """
        Obtain the bin information from a histogram.

        Parameters
        ----------
        ws : str
            Name of histogram.

        Returns
        -------
        signal : array
            Data signal.
        error : array
            Data uncertanies.
        x0, x1, ... : array
            Dense bin center coordinates.

        """

        signal = mtd[ws].getSignalArray().copy()
        error = np.sqrt(mtd[ws].getErrorSquaredArray())

        dims = [mtd[ws].getDimension(i) for i in range(mtd[ws].getNumDims())]

        xs = [
            np.linspace(
                dim.getMinimum(), dim.getMaximum(), dim.getNBoundaries()
            )
            for dim in dims
        ]

        xs = [0.5 * (x[1:] + x[:-1]) for x in xs]

        xs = np.meshgrid(*xs, indexing="ij")

        return signal, error, *xs

    def extract_counts(self, ws):
        """
        Obtain the bin counts from a histogram.

        Parameters
        ----------
        ws : str
            Name of histogram.

        Returns
        -------
        Counts : array
            Number of events.

        """

        return mtd[ws].getNumEventsArray().copy()

    def extract_axis_info(self, ws):
        """
        Obtain the axis information from a histogram.

        Parameters
        ----------
        ws : str
            Name of histogram.

        Returns
        -------
        UB : 3x3-matrix
            UB-matrix.
        W : 3x3-matrix
            Projection matrix.
        titles : list
            Axis names and units.
        x0, x1, ... : array
            Bin center coordinates.

        """

        ei = mtd[ws].getExperimentInfo(0)

        UB = ei.sample().getOrientedLattice().getUB().copy()

        if len(list(mtd[ws].getBasisVector(0))) == mtd[ws].getNumDims():
            W = np.column_stack([mtd[ws].getBasisVector(i) for i in range(3)])
        W = np.array(ei.run().getProperty("W_MATRIX").value).reshape(3, 3)

        dims = [mtd[ws].getDimension(i) for i in range(mtd[ws].getNumDims())]

        titles = [dim.name + " " + dim.getUnits() for dim in dims]

        xs = [
            np.linspace(
                dim.getMinimum(), dim.getMaximum(), dim.getNBoundaries()
            )
            for dim in dims
        ]

        xs = [0.5 * (x[1:] + x[:-1]) for x in xs]

        return UB, W, titles, xs

    def check_volume_preservation(self, ws):
        UB, W, *_ = self.extract_axis_info(ws)

        det = np.linalg.det(2 * np.pi * UB @ W)

        assert np.isclose(det, 1), "Volume not preserved: det={}".format(det)

    def delete_workspace(self, ws):
        """
        Delete workspace.

        Parameters
        ----------
        ws : str
            Workspace to remove.

        """

        if mtd.doesExist(ws):
            DeleteWorkspace(Workspace=ws)

    def combine_histograms(self, ws, merge):
        """
        Add two histogram workspaces together.

        Parameters
        ----------
        ws : str
            Name of histogram to be added.
        merge : str
            Name of histogram to be accumulated.

        """

        if not mtd.doesExist(merge):
            CloneWorkspace(InputWorkspace=ws, OutputWorkspace=merge)

        else:
            PlusMD(LHSWorkspace=merge, RHSWorkspace=ws, OutputWorkspace=merge)

        if mtd[ws].getNumExperimentInfo() > 0:
            for prop in mtd[ws].getExperimentInfo(0).run().getProperties():
                if prop.type in ["string", "number"]:
                    log_type = "String" if prop.type == "string" else "Number"
                    AddSampleLog(
                        Workspace=merge,
                        LogName=prop.name,
                        LogText=str(prop.value),
                        LogUnit=str(prop.units),
                        LogType=log_type,
                    )

        DeleteWorkspace(Workspace=ws)

    def divide_histograms(self, ws, num, den):
        """
        Divide two histogram workspaces.

        Parameters
        ----------
        ws : str
            Name of resulting histogram.
        num : str
            Name of numerator histogram.
        den : str
            Name of denominator histogram.

        """

        DivideMD(LHSWorkspace=num, RHSWorkspace=den, OutputWorkspace=ws)

    def subtract_histograms(self, ws, ws1, ws2):
        """
        Difference between two histograms.

        Parameters
        ----------
        ws : str
            Name of resulting histogram.
        ws1 : str
            Name of first histogram.
        ws2 : str
            Name of second histogram.

        """

        MinusMD(LHSWorkspace=ws1, RHSWorkspace=ws2, OutputWorkspace=ws)

    def load_histograms(self, filename, ws):
        """
        Load histograms file.

        Parameters
        ----------
        filename : str
            Name of peaks file with extension .nxs.
        ws : str
            Name of histogram to be added.

        """

        LoadMD(Filename=filename, OutputWorkspace=ws, LoadHistory=False)

    def combine_histogram_files(self, files, merge, n_proc=None):
        """
        Merge histogram files into a single accumulated workspace.

        The first file is loaded as a full MDHistoWorkspace to provide the
        bin geometry, sample logs, and experiment info for the merge. The
        signal and error-squared arrays of the remaining files are read
        directly with h5py instead of being loaded through Mantid, since
        only those two arrays are needed for the sum, and are accumulated
        onto the first workspace's arrays. Each remaining file's own
        per-index "log_<n>" sample logs (see combine_splits) are read back
        the same way and reapplied, since they otherwise only survive from
        the first file.

        Parameters
        ----------
        files : list
            Histogram filenames to combine. The first is used as the base.
        merge : str
            Name of the combined workspace to create.
        n_proc : int, optional
            Number of worker processes used to read the remaining files.
            The default is None (serial reads).

        """

        self.load_histograms(files[0], merge)

        rest = files[1:]

        if len(rest) == 0:
            return

        signal = mtd[merge].getSignalArray().copy()
        error_sq = mtd[merge].getErrorSquaredArray().copy()

        if n_proc is None or n_proc <= 1 or len(rest) == 1:
            arrays = [_read_signal_error_squared(file) for file in rest]
        else:
            with ProcessPoolExecutor(
                max_workers=min(n_proc, len(rest))
            ) as executor:
                arrays = list(executor.map(_read_signal_error_squared, rest))

        for sig, err_sq in arrays:
            signal += sig
            error_sq += err_sq

        mtd[merge].setSignalArray(signal)
        mtd[merge].setErrorSquaredArray(error_sq)

        for file in rest:
            for name, (value, units) in _read_index_logs(file).items():
                AddSampleLog(
                    Workspace=merge,
                    LogName=name,
                    LogText=str(value),
                    LogUnit=str(units),
                    LogType="Number",
                )

    def save_histograms(self, filename, ws, sample_logs=False):
        """
        Save histograms file.

        Parameters
        ----------
        filename : str
            Name of peaks file with extension .nxs.
        ws : str
            Name of histogram to be added.

        """

        try:
            SaveMD(
                Filename=filename,
                InputWorkspace=ws,
                SaveHistory=False,
                SaveInstrument=sample_logs,
                SaveSample=sample_logs,
                SaveLogs=sample_logs,
            )
        except RuntimeError as e:
            if "Cannot open file" in str(e):
                print("Failed to save {}".format(filename))
            else:
                raise e

    def merge_Q_sample(self, filenames, filename, merge):
        """
        Merge Q-sample files into one.

        Parameters
        ----------
        filenames : list
            Name of Q-sample filenames to be combined.
        filename: str
            Name of Q-sample filename to be saved.
        merge : str
            Name of Q-sample workspace to be accumulated.

        """

        MergeMDFiles(
            Filenames=filenames,
            OutputFilenames=filename,
            Parallel=True,
            OutputWorkspace=merge,
        )

    def combine_Q_sample(self, combine, merge):
        """
        Merge Q-sample workspaces into one.

        Parameters
        ----------
        combine : list
            Name of Q-sample workspaces to be accumulated.
        merge : str
            Name of combined Q-sample workspace.

        """

        MergeMD(InputWorkspaces=combine, OutputWorkspace=merge)

        DeleteWorkspaces(WorkspaceList=combine)

    def add_UBW(self, ws, ub_file, projections, run_number=None):
        """
        Attach sample UB and projection matrix to workspace

        Parameters
        ----------
        ws : str
            Name of histogram to be added.
        filename : str
            Name of UB file with extension .mat.
        projections : list
            Axis projections.

        """

        CreateSingleValuedWorkspace(OutputWorkspace="ubw")

        W = np.column_stack(projections)

        W_MATRIX = ",".join(9 * ["{}"]).format(*W.flatten())

        LoadIsawUB(
            InputWorkspace="ubw",
            Filename=ub_file.replace("*", str(run_number)),
        )

        if mtd.doesExist(ws):
            AddSampleLog(
                Workspace=ws,
                LogName="W_MATRIX",
                LogText=W_MATRIX,
                LogType="String",
            )

            run = mtd[ws].getExperimentInfo(0).run()
            run.addProperty("W_MATRIX", list(W.flatten() * 1.0), True)

            CopySample(
                InputWorkspace="ubw",
                OutputWorkspace=ws,
                CopyName=False,
                CopyMaterial=False,
                CopyEnvironment=False,
                CopyLattice=True,
                CopyOrientationOnly=False,
            )

            logs, units = {}, None
            for prop in run.getProperties():
                if "log_" in prop.name and prop.type == "number":
                    num = int(prop.name.split("_")[1])
                    logs[num] = prop.value
                    units = prop.units

            keys = list(logs.keys())
            keys.sort()

            ref = logs[0] if units == "Seconds" else 0

            data = []
            for key in keys:
                data.append(logs[key] - ref)

            if len(data) > 0:
                AddSampleLog(
                    Workspace=ws, LogName="log", LogText="0", LogType="String"
                )
                run.addProperty("log", data, True)

    def get_resolution_in_Q(self, lamda, two_theta):
        """
        Obtain the wavelength and detector-dependent Q-resolution

        Parameters
        ----------
        lamda : float
            Incident wavelength.
        two_theta : float
            Detector scattering angle in degrees.

        Returns
        -------
        dQ : array
            Q-resolution.

        """

        dl = 1e-3 * lamda
        da = 2 * self.dt

        theta = 0.5 * np.deg2rad(two_theta)

        k = 2 * np.pi / lamda

        eta = dl / lamda / da

        dQ0 = k * np.sqrt(np.cos(theta) ** 2 + (2 * eta * np.sin(theta)) ** 2)
        dQ1 = 2 * k * np.cos(theta) * np.sin(theta)
        dQ2 = k * np.sin(theta)

        return np.array([dQ0, dQ1, dQ2]) * da

    def clear_norm(self, md):
        for suffix in ["_data", "_norm", "_bkg_data", "_bkg_norm", "_result"]:
            if mtd.doesExist(md + suffix):
                DeleteWorkspace(Workspace=md + suffix)

    def bin_in_Q(self, md, extents, bins, projections):
        """
        Histogram data into Q-space.

        Parameters
        ----------
        md : str
            3D Q-space data.
        extents : list
            Min/max pairs for each dimension.
        bins : list
            Number of bins for each dimension.
        projections : list
            Direction of projection for each dimension.

        """

        if mtd.doesExist(md):
            extents = np.array(extents).flatten().tolist()

            u0, u1, u2 = projections

            bins[bins == 0] = 1

            BinMD(
                InputWorkspace=md,
                AxisAligned=False,
                BasisVector0="Q_x,Angstrom^-1,{},{},{}".format(*u0),
                BasisVector1="Q_y,Angstrom^-1,{},{},{}".format(*u1),
                BasisVector2="Q_z,Angstrom^-1,{},{},{}".format(*u2),
                OutputExtents=extents,
                OutputBins=bins,
                OutputWorkspace=md + "_bin",
            )

            y, e, x0, x1, x2 = self.extract_bin_info(md + "_bin")

            return y, e, x0, x1, x2

    def bin_events_in_Q(self, event_name, centers, half_widths, R, bins):
        """
        Histogram the raw events about each of several Q-sample centers
        into a cube, straight from the events rather than by converting to
        MD: only the pixels whose lines Q = k u cross each cube, and only
        the momenta that can reach it, are read.

        Parameters
        ----------
        event_name : str
            Name of the events, in momentum, with "detectors" from
            `preprocess_detectors`.
        centers : list
            Q-sample center of each cube.
        half_widths : list
            Half the side of each cube.
        R : array
            Goniometer matrix.
        bins : int
            Number of bins along each side.

        Returns
        -------
        boxes : list
            For each cube, the counts and the Q-sample coordinates of the
            bin centers (each indexed as [i, j, k] along the three axes).

        """

        ws = mtd[event_name]
        detectors = mtd["detectors"]

        two_theta = np.asarray(detectors.column("TwoTheta"), dtype=float)
        azimuthal = np.asarray(detectors.column("Azimuthal"), dtype=float)
        spectra = np.asarray(detectors.column("detIDMap"))
        valid = np.isfinite(np.asarray(detectors.column("L2"), dtype=float))

        # Q = k u, with u as for the events (MDTransfQ3D), in Q-sample
        s = np.sin(two_theta)
        u = np.column_stack(
            [s * np.cos(azimuthal), s * np.sin(azimuthal), np.cos(two_theta)]
        )
        u[:, 2] -= 1.0
        if config["Q.convention"] != "Crystallography":
            u = -u
        u = u @ np.asarray(R)
        u_norm = np.linalg.norm(u, axis=1)
        valid &= u_norm > 1e-10
        u_hat = np.divide(
            u, u_norm[:, None], out=np.zeros_like(u), where=valid[:, None]
        )

        boxes = []
        for center, half_width in zip(centers, half_widths):
            center = np.asarray(center, dtype=float)
            distance = np.linalg.norm(center)
            # the lines that can reach the cube's bounding sphere
            bound = half_width * np.sqrt(3)
            if distance > bound:
                cos_min = np.cos(np.arcsin(bound / distance))
                rows = np.flatnonzero(
                    valid & (u_hat @ (center / distance) >= cos_min)
                )
            else:
                rows = np.flatnonzero(valid)

            Qs, weights = [], []
            for row in rows:
                k_min = (distance - bound) / u_norm[row]
                k_max = (distance + bound) / u_norm[row]
                events = ws.getSpectrum(int(spectra[row]))
                k = np.asarray(events.getTofs())
                keep = (k >= k_min) & (k <= k_max)
                if np.any(keep):
                    Qs.append(np.outer(k[keep], u[row]))
                    weights.append(np.asarray(events.getWeights())[keep])

            edges = [
                np.linspace(c - half_width, c + half_width, bins + 1)
                for c in center
            ]
            if Qs:
                counts, _ = np.histogramdd(
                    np.vstack(Qs), bins=edges, weights=np.concatenate(weights)
                )
            else:
                counts = np.zeros((bins, bins, bins))

            centers_1d = [0.5 * (e[1:] + e[:-1]) for e in edges]
            boxes.append((counts, *np.meshgrid(*centers_1d, indexing="ij")))

        return boxes

    def integrate_radial_profiles(
        self,
        event_name,
        centers,
        covariances,
        R,
        transverse_sigma=6.0,
        radial_sigma=7.5,
        max_extent=np.inf,
        solid_angle="sa",
        flux="flux",
        n_sub=4,
        profile_bins=None,
        max_offset=2.0,
        min_signal_to_noise=10.0,
        background=None,
        background_scale=1.0,
    ):
        """
        Integrate each peak by fitting its profile along Q only, summing
        over a disc across it, so that everything at the peak's |Q| within
        the disc is included: a peak split by grains misoriented by a small
        rotation, whose parts have the same |Q|, is integrated whole.

        The region is the cylinder along n = c / |c| through the peak
        center c, of radius transverse_sigma of the peak's largest
        transverse standard deviation, between the spheres within
        radial_sigma of its radial one of |c|, each at most max_extent.
        Its counts, binned in |Q| in bins of a quarter of the radial
        standard deviation, are fitted by Poisson maximum likelihood
        with a Gaussian in |Q| of the peak's radial standard deviation,
        uniform over the disc, on a flat background and the scaled
        counts of a reference background if given (with its center in
        |Q| relaxed, within max_offset, for a strong enough peak),
        normalized by flux and solid angle as IntegratePeaksShapeMD is:
        the expected counts are those along each pixel's line Q = k u
        through the region. The events are counts, not
        background-subtracted, so that the fit is a Poisson one.

        Where the disc is not uniformly exposed (e.g. at the edge of a
        detector) a peak uniform over it is not normalized as one at its
        center is, so the intensity is then scaled by the coverage: the
        exposure of the peak uniform over the disc over that of the peak
        with its own transverse Gaussian. A single peak is then normalized
        as by a profile fit; a peak split across a partly exposed disc
        is not exactly.

        Parameters
        ----------
        event_name : str
            Name of the events, in momentum, cropped for normalization, with
            "detectors" from `preprocess_detectors`.
        centers : list
            Q-sample center of each peak.
        covariances : list
            Q-sample covariance (standard deviation scale) of each peak.
        R : array
            Goniometer matrix.
        transverse_sigma : float, optional
            Radius of the disc in transverse standard deviations. The default
            is 6.
        radial_sigma : float, optional
            Half-length of the region in radial standard deviations. The
            default is 7.5.
        max_extent : float, optional
            Largest half-length and disc radius, e.g. to keep the region
            clear of other peaks. The default is unbounded.
        solid_angle : str, optional
            Name of solid angle workspace. The default is "sa".
        flux : str, optional
            Name of integrated flux workspace. The default is "flux".
        n_sub : int, optional
            Number of steps along each pixel's line through each radial bin
            for the exposure. The default is 4.
        profile_bins : int, optional
            If given, also return each peak's profiles, for plotting: the
            counts in the radial bins with those expected from the fit, and
            the counts across the disc in this many bins along each
            transverse axis. The default is None.
        max_offset : float, optional
            Largest radial offset of the center of a peak of at least
            min_signal_to_noise, in its radial standard deviations; 0 keeps
            every center fixed. The default is 2.
        min_signal_to_noise : float, optional
            Smallest intensity over sigma (with the center fixed) for which
            the center is relaxed. The default is 10.
        background : str, optional
            Name of reference background events (e.g. an empty container),
            in momentum like the events, whose counts along the same lines
            through the region, times background_scale, are a known part of
            the expected counts. The default is None.
        background_scale : float, optional
            Scale of the reference background to the events, e.g. the ratio
            of their proton charges. The default is 1.

        Returns
        -------
        results : list of dict
            For each peak, "intensity" and "sigma", the "counts" in the
            region, the number of "pixels" through it, the peak's
            "radial_sigma", the region's "half_length" and "disc_radius",
            the "coverage", 1 if the disc is uniformly exposed, the radial
            "offset" of the fitted center, and the scaled "reference"
            background counts in the region. With profile_bins, also a
            "profile" dict: the radial bin "edges", the "counts" in them and
            the expected "peak", flat "background" and "reference" counts
            from the fit (for the peak uniform over the disc), the
            "transverse" counts in a square of profile_bins bins across the
            disc (along the peak's transverse axes, as for "t_sigmas"), and
            its "t_edges".

        """

        ws = mtd[event_name]
        detectors = mtd["detectors"]

        two_theta = np.asarray(detectors.column("TwoTheta"), dtype=float)
        azimuthal = np.asarray(detectors.column("Azimuthal"), dtype=float)
        spectra = np.asarray(detectors.column("detIDMap")).astype(int)
        det_ids = np.asarray(detectors.column("DetectorID")).astype(int)
        valid = np.isfinite(np.asarray(detectors.column("L2"), dtype=float))

        # Q = k u, with u as for the events (MDTransfQ3D), in Q-sample
        s = np.sin(two_theta)
        u = np.column_stack(
            [s * np.cos(azimuthal), s * np.sin(azimuthal), np.cos(two_theta)]
        )
        u[:, 2] -= 1.0
        if config["Q.convention"] != "Crystallography":
            u = -u
        u = u @ np.asarray(R)

        # each pixel's exposure as for IntegratePeaksShapeMD: its solid
        # angle times the proton charge, its integrated flux spectrum, and
        # its momentum band from CropWorkspaceForMDNorm
        run = ws.run()
        k_low = np.asarray(run["MDNorm_low"].value, dtype=float)[spectra]
        k_high = np.asarray(run["MDNorm_high"].value, dtype=float)[spectra]
        charge = run.getProtonCharge()

        sa_ws, flux_ws = mtd[solid_angle], mtd[flux]
        sa_index = sa_ws.getDetectorIDToWorkspaceIndexMap(False, True)
        flux_index = flux_ws.getDetectorIDToWorkspaceIndexMap(False, True)
        spectrum_info = ws.spectrumInfo()

        weight = np.zeros(len(u))
        pixel_flux = np.full(len(u), -1)
        for row in np.flatnonzero(valid):
            det_id = int(det_ids[row])
            if (
                spectrum_info.isMasked(int(spectra[row]))
                or det_id not in sa_index
                or det_id not in flux_index
            ):
                valid[row] = False
                continue
            weight[row] = sa_ws.readY(sa_index[det_id])[0] * charge
            pixel_flux[row] = flux_index[det_id]

        fluxes = {}
        for j in np.unique(pixel_flux[valid]):
            y = np.asarray(flux_ws.readY(int(j)), dtype=float)
            x = np.asarray(flux_ws.readX(int(j)), dtype=float)[: len(y)]
            fluxes[int(j)] = (x, y)

        def integrated_flux(k, x, y):
            # as interpolateIntegratedFlux: 0 below x[0], y[-1] above x[-1]
            return np.interp(k, x, y, left=0.0, right=y[-1])

        bkg_ws, bkg_index = None, {}
        if background is not None and mtd.doesExist(background):
            bkg_ws = mtd[background]
            bkg_index = bkg_ws.getDetectorIDToWorkspaceIndexMap(False, True)

        results = []
        for center, cov in zip(centers, covariances):
            c = np.asarray(center, dtype=float)
            cov = np.asarray(cov, dtype=float)
            Q = np.linalg.norm(c)
            n = c / Q

            sigma_r = np.sqrt(n @ cov @ n)
            P = np.eye(3) - np.outer(n, n)
            values, vectors = np.linalg.eigh(P @ cov @ P)
            # the two transverse axes (the smallest eigenvalue, 0, is along n)
            t_axes = vectors[:, 1:]
            t_sigmas = np.sqrt(np.maximum(values[1:], 1e-300))
            T = min(transverse_sigma * t_sigmas.max(), max_extent)
            half = min(radial_sigma * sigma_r, max_extent)

            result = {
                "intensity": 0.0,
                "sigma": 0.0,
                "counts": 0.0,
                "pixels": 0,
                "coverage": np.nan,
                "offset": 0.0,
                "reference": 0.0,
                "radial_sigma": sigma_r,
                "half_length": half,
                "disc_radius": T,
            }
            results.append(result)

            un = u @ n
            u_norm = np.linalg.norm(u, axis=1)
            u_perp = u - np.outer(un, n)
            u_perp_norm = np.linalg.norm(u_perp, axis=1)

            # the lines through the region, and their momenta in it: along
            # a line the radial coordinate is r = k |u| - Q, the distance
            # from |Q| of the peak, so that everything at the same |Q| is in
            # the same bin, and the distance from the axis k |u_perp|
            rows = np.flatnonzero(
                valid & (un > 0) & ((Q - half) * u_perp_norm <= T * u_norm)
            )
            k1 = np.maximum((Q - half) / u_norm[rows], k_low[rows])
            k2 = np.minimum((Q + half) / u_norm[rows], k_high[rows])
            k2 = np.minimum(
                k2,
                np.divide(
                    T,
                    u_perp_norm[rows],
                    out=np.full(len(rows), np.inf),
                    where=u_perp_norm[rows] > 0,
                ),
            )
            inside = k2 > k1
            rows, k1, k2 = rows[inside], k1[inside], k2[inside]
            result["pixels"] = len(rows)

            # Radial bins of a quarter of the peak's radial standard
            # deviation, and in each the exposure, along each line through
            # it in n_sub steps, of a uniform background (B), of the peak
            # uniform over the disc (G, at any radial offset), and of the
            # peak with its own transverse Gaussian (for the coverage).
            n_bins = max(int(np.ceil(8 * half / sigma_r)), 20)
            edges = np.linspace(-half, half, n_bins + 1)
            norm_r = 1 / (np.sqrt(2 * np.pi) * sigma_r)
            norm_t = 1 / (2 * np.pi * t_sigmas[0] * t_sigmas[1])
            area = np.pi * T**2
            r_steps, phi_steps, t_steps, bin_steps = [], [], [], []
            r_events, w_events, t_events = [], [], []
            reference = np.zeros(n_bins)
            for row, a, b in zip(rows, k1, k2):
                x, y = fluxes[int(pixel_flux[row])]
                nodes = np.clip((Q + edges) / u_norm[row], a, b)
                k = np.linspace(nodes[:-1], nodes[1:], n_sub + 1).T
                phi_steps.append(
                    np.diff(integrated_flux(k, x, y), axis=1).ravel()
                    * weight[row]
                )
                k_mid = 0.5 * (k[:, 1:] + k[:, :-1]).ravel()
                r_steps.append(k_mid * u_norm[row] - Q)
                t = np.outer(k_mid, u_perp[row] @ t_axes) / t_sigmas
                t_steps.append(norm_t * np.exp(-0.5 * np.sum(t**2, axis=1)))
                bin_steps.append(np.repeat(np.arange(n_bins), n_sub))

                events = ws.getSpectrum(int(spectra[row]))
                k_events = np.asarray(events.getTofs())
                keep = (k_events >= a) & (k_events <= b)
                if np.any(keep):
                    r_events.append(k_events[keep] * u_norm[row] - Q)
                    w_events.append(np.asarray(events.getWeights())[keep])
                    if profile_bins:
                        t_events.append(
                            np.outer(k_events[keep], u_perp[row] @ t_axes)
                        )

                # the reference background along the same line
                if bkg_ws is not None and int(det_ids[row]) in bkg_index:
                    events = bkg_ws.getSpectrum(bkg_index[int(det_ids[row])])
                    k_events = np.asarray(events.getTofs())
                    keep = (k_events >= a) & (k_events <= b)
                    if np.any(keep):
                        reference += np.histogram(
                            k_events[keep] * u_norm[row] - Q,
                            bins=edges,
                            weights=np.asarray(events.getWeights())[keep],
                        )[0]
            reference *= background_scale

            if not r_events:
                continue

            r_steps = np.concatenate(r_steps)
            phi_steps = np.concatenate(phi_steps)
            t_steps = np.concatenate(t_steps)
            bin_steps = np.concatenate(bin_steps)
            B = np.bincount(bin_steps, weights=phi_steps, minlength=n_bins)

            def exposure(offset, gradient=False):
                z = (r_steps - offset) / sigma_r
                g_r = norm_r * np.exp(-0.5 * z**2) * phi_steps
                G = np.bincount(bin_steps, weights=g_r, minlength=n_bins)
                G /= area
                if gradient:
                    dG = np.bincount(
                        bin_steps, weights=g_r * z / sigma_r, minlength=n_bins
                    )
                    return G, dG / area
                return G, np.sum(g_r * t_steps)

            r = np.concatenate(r_events)
            w = np.concatenate(w_events)
            counts = np.histogram(r, bins=edges, weights=w)[0]
            N = counts.sum()
            result["counts"] = N
            result["reference"] = reference.sum()

            def fit(offset, start=None):
                # Poisson maximum likelihood of the binned counts, expected
                # I G + b B + reference, at a radial offset, by EM from start
                G, _ = exposure(offset)
                G_sum, B_sum = G.sum(), B.sum()
                I, bkg = start or (0.5 * N / G_sum, 0.5 * N / B_sum)
                for _ in range(1000):
                    mu = np.maximum(I * G + bkg * B + reference, 1e-300)
                    I_new = I * np.sum(counts * G / mu) / G_sum
                    bkg_new = bkg * np.sum(counts * B / mu) / B_sum
                    # relative to the scales of all the counts as either
                    converged = (
                        abs(I_new - I) <= 1e-9 * N / G_sum
                        and abs(bkg_new - bkg) <= 1e-9 * N / B_sum
                    )
                    I, bkg = I_new, bkg_new
                    if converged:
                        break
                mu = np.maximum(I * G + bkg * B + reference, 1e-300)
                log_likelihood = np.sum(counts * np.log(mu) - mu)
                return I, bkg, log_likelihood

            def uncertainty(I, bkg, offset, free_offset):
                # from the information over (I, b), and the offset if free
                G, dG = exposure(offset, gradient=True)
                mu = np.maximum(I * G + bkg * B + reference, 1e-300)
                J = [G, B]
                if free_offset:
                    J.append(I * dG)
                J = np.vstack(J)
                information = (J * (counts / mu**2)) @ J.T
                try:
                    return np.sqrt(np.linalg.inv(information)[0, 0])
                except np.linalg.LinAlgError:
                    return np.nan

            if B.sum() <= 0 or exposure(0.0)[0].sum() <= 0:
                continue

            offset = 0.0
            I, bkg, log_likelihood = fit(offset)
            sigma = uncertainty(I, bkg, offset, False)

            # Relax the center along n of a strong enough peak, within
            # max_offset of its radial standard deviations, to follow a
            # calibration or lattice that moves it; a weaker one keeps its
            # predicted center, as fitting it would chase the noise.
            free_offset = (
                max_offset > 0
                and np.isfinite(sigma)
                and sigma > 0
                and I / sigma >= min_signal_to_noise
            )
            if free_offset:
                bound = max_offset * sigma_r
                start = (I, bkg)
                search = scipy.optimize.minimize_scalar(
                    lambda d: -fit(d, start)[2],
                    bounds=(-bound, bound),
                    method="bounded",
                    options={"xatol": 1e-3 * sigma_r},
                )
                if -search.fun > log_likelihood:
                    offset = search.x
                    I, bkg, log_likelihood = fit(offset, start)
                sigma = uncertainty(I, bkg, offset, True)

            G, G_peak = exposure(offset)
            if G_peak <= 0:
                continue
            result["coverage"] = G.sum() / G_peak
            result["offset"] = offset
            result["intensity"] = I * result["coverage"]
            result["sigma"] = sigma * result["coverage"]

            if profile_bins:
                t_edges = np.linspace(-T, T, profile_bins + 1)
                transverse, _, _ = np.histogram2d(
                    *np.vstack(t_events).T,
                    bins=[t_edges, t_edges],
                    weights=w,
                )
                result["profile"] = {
                    "edges": edges,
                    "counts": counts,
                    "peak": I * G,
                    "background": bkg * B,
                    "reference": reference,
                    "transverse": transverse,
                    "t_edges": t_edges,
                    "t_sigmas": t_sigmas,
                    "offset": offset,
                }

        return results

    def bin_Q_sample_to_hkl(self, md, peaks, hkl_histo, bins=201, d_min=None):
        """
        Bin Q-sample data into a rough HKL histogram for a diagnostic check
        of whether the data is well aligned with the UB from a peaks
        workspace.

        Parameters
        ----------
        md : str
            Name of Q-sample MD workspace.
        peaks : str
            Name of peaks workspace providing the UB matrix.
        hkl_histo : str
            Name of output HKL histogram workspace.
        bins : int, optional
            Number of bins per dimension. The default is 201.
        d_min : float, optional
            Minimum d-spacing to bound hkl by instead of the instrument
            Q-coverage. The default is None.

        """

        if mtd.doesExist(md) and mtd.doesExist(peaks):
            hkl_min, hkl_max = self.get_hkl_limits(peaks, d_min)

            extents = list(itertools.chain(*zip(hkl_min, hkl_max)))

            ConvertQtoHKLMDHisto(
                InputWorkspace=md,
                PeaksWorkspace=peaks,
                Extents=extents,
                Bins=3 * [bins],
                OutputWorkspace=hkl_histo,
            )

    def slice_extents(self, UB, hkl):
        UB = np.asarray(UB, dtype=float)
        hkl = np.asarray(hkl, dtype=float)

        offsets = np.array(list(itertools.product([-0.8, 0.8], repeat=3)))
        corners_hkl = hkl[None, :] + offsets

        corners_Q = (2 * np.pi * UB @ corners_hkl.T).T

        Qxmin, Qymin, Qzmin = corners_Q.min(axis=0)
        Qxmax, Qymax, Qzmax = corners_Q.max(axis=0)

        return Qxmin, Qxmax, Qymin, Qymax, Qzmin, Qzmax

    def slice_roi(self, md, UB, hkl):
        SliceMD(
            InputWorkspace=md,
            AxisAligned=False,
            BasisVector0="Q_sample_x,Angstrom^-1,1,0,0",
            BasisVector1="Q_sample_y,Angstrom^-1,0,1,0",
            BasisVector2="Q_sample_z,Angstrom^-1,0,0,1",
            OutputExtents=self.slice_extents(UB, hkl),
            OutputBins="1,1,1",
            OutputWorkspace=md + "_slice",
        )

    def update_logs_for_time(self, ws):
        log = mtd[ws].run().getProperty("duration")
        t_max = log.value
        t_units = log.units
        values = np.linspace(0, t_max, 10000)
        times = mtd[ws].run().startTime().totalNanoseconds() + values * 1e9
        log = FloatTimeSeriesProperty("time")
        for t, v in zip(times, values):
            log.addValue(t, v)
        mtd[ws].run()["time"] = log
        mtd[ws].run().getProperty("time").units = t_units

    def log_split_info(
        self, ws, log_name, log_limits, log_bins, log_ramp="Both"
    ):
        """
        Generate split information for filtering events by log values.

        Parameters
        ----------
        ws : str
            Workspace with log time and values.
        log_name : str
            Name of the log.
        log_limits : list, float
            Min/max values of log (bin center).
        log_bins : int
            Number of equally space bins.
        log_ramp : str
            Filter log by ramp direction. The default is `Both`.

        """

        run = mtd[ws].run()
        log = run.getProperty(log_name) if run.hasProperty(log_name) else None

        if log is not None:
            if log_bins > 0:
                assert log is not None
                log_min, log_max = log_limits
                log_interval = (log_max - log_min) / (log_bins - 1)

                GenerateEventsFilter(
                    InputWorkspace=ws,
                    OutputWorkspace="split",
                    InformationWorkspace="info",
                    LogName=log_name,
                    MinimumLogValue=log_min,
                    MaximumLogValue=log_max,
                    LogValueInterval=log_interval,
                    LogBoundary="Left",
                    FilterLogValueByChangingDirection=log_ramp,
                )

                log_vals = np.linspace(
                    log_min,
                    log_max,
                    log_bins,
                )

            else:
                log_vals = log.timeAverageValue()

            log_units = log.units
        else:
            start_time = np.datetime64(run.getProperty("start_time").value)
            duration = run.getProperty("duration").value
            log_vals = float(start_time.astype(np.int64) * 1e-9 + duration / 2)
            log_units = "Seconds"

        return log_vals, log_units

    def combine_splits(self, md, log_name, log_vals, log_units, index, runs):
        """
        Remove all accumulation workspaces.

        Parameters
        ----------
        md : str
            Base name of histogram.

        """

        workspaces = ["_data", "_norm", "_bkg_data", "_bkg_norm"]

        ws = md + "_result"

        dims = [mtd[ws].getDimension(i) for i in range(mtd[ws].getNumDims())]

        extents, bins, names, units = [], [], [], []

        if type(log_vals) is float:
            extents.append(0.5)
            extents.append(0.5 + len(runs))
            bins.append(len(runs))
            names.append("bin")
            units.append("index")
        else:
            interval = np.diff(log_vals).mean()
            extents.append(log_vals[0] - 0.5 * interval)
            extents.append(log_vals[-1] + 0.5 * interval)
            bins.append(len(log_vals))
            names.append(log_name)
            units.append(log_units)

        for dim in dims:
            extents.append(dim.getMinimum())
            extents.append(dim.getMaximum())
            bins.append(dim.getNBins())
            names.append(dim.name)
            units.append(dim.getUnits())

        for ws in workspaces:
            if mtd.doesExist(md + ws):
                if not mtd.doesExist(md + ws + "_split"):
                    CreateMDHistoWorkspace(
                        SignalInput=np.zeros(np.prod(bins)),
                        ErrorInput=np.zeros(np.prod(bins)),
                        Dimensionality=len(dims) + 1,
                        Extents=extents,
                        NumberOfBins=bins,
                        Names=names,
                        Units=units,
                        OutputWorkspace=md + ws + "_split",
                    )
                    if type(log_vals) is float:
                        AddSampleLog(
                            Workspace=md + ws + "_split",
                            LogName="log_index",
                            LogText=str(log_name),
                            LogUnit=str(log_units),
                            LogType="String",
                        )

                if type(log_vals) is float:
                    AddSampleLog(
                        Workspace=md + ws + "_split",
                        LogName="log_{}".format(index),
                        LogText=str(log_vals),
                        LogUnit=str(log_units),
                        LogType="Number",
                    )

                signal = mtd[md + ws + "_split"].getSignalArray().copy()
                signal[index] += mtd[md + ws].getSignalArray()
                mtd[md + ws + "_split"].setSignalArray(signal)

                error_sq = (
                    mtd[md + ws + "_split"].getErrorSquaredArray().copy()
                )
                error_sq[index] += mtd[md + ws].getErrorSquaredArray()
                mtd[md + ws + "_split"].setErrorSquaredArray(error_sq)

                DeleteWorkspace(Workspace=md + ws)


class MonochromaticData(BaseDataModel):
    def __init__(self, instrument_config):
        super(MonochromaticData, self).__init__(instrument_config)

        self.laue = False

    def load_data(self, histo_name, IPTS, runs):
        """
        Load raw data into detector counts vs rotation index.

        Parameters
        ----------
        histo_name : str
            Name of raw histogram data.
        IPTS : int
            Proposal number.
        runs : list, int
            List of run number(s).
        grouping : str, optional
            Options for grouping pixels.

        """

        filenames = self.file_names(IPTS, runs)

        if self.instrument == "DEMAND":
            HB3AAdjustSampleNorm(
                Filename=filenames,
                OutputType="Detector",
                NormaliseBy="None",
                Grouping=self.grouping,
                OutputWorkspace=histo_name,
            )
            run = mtd[histo_name].getExperimentInfo(0).run()
            self.scale = run.getProperty("time").value

        else:
            LoadWANDSCD(
                Filename=filenames,
                Grouping=self.grouping,
                OutputWorkspace=histo_name,
            )
            run = mtd[histo_name].getExperimentInfo(0).run()
            self.scale = run.getProperty("duration").value

        self.theta_max = 0.5 * np.max(run.getProperty("TwoTheta").value)

        if run.hasProperty("wavelength"):
            wl = float(run.getProperty("wavelength").value)
            self.wavelength = wl
            self.wavelength_band = [0.98 * wl, 1.02 * wl]

        self.Q_max = 4 * np.pi / self.wavelength * np.sin(self.theta_max)

        self.set_goniometer(histo_name)

    def convert_to_Q_sample(self, histo_name, md_name, lorentz_corr=False):
        """
        Convert raw data to Q-sample.

        Parameters
        ----------
        histo_name : str
            Name of raw histogram data.
        md_name : str
            Name of Q-sample workspace.
        lorentz_corr : bool, optional
            Apply Lorentz correction. The default is False.

        """

        if mtd.doesExist(histo_name):
            Q_min_vals, Q_max_vals = self.get_min_max_values()

            ConvertHFIRSCDtoMDE(
                InputWorkspace=histo_name,
                Wavelength=self.wavelength,
                LorentzCorrection=lorentz_corr,
                MinValues=Q_min_vals,
                MaxValues=Q_max_vals,
                OutputWorkspace=md_name,
                SplitInto=2,
            )

    def load_generate_normalization(self, filename, histo_name=None):
        """
        Load a vanadium file and generate normalization data.
        Provided a histogram workspace name, generate corresponding shape.

        Parameters
        ----------
        filename : str
            Vanadium file.
        histo_name : str, optional
            Name of raw histogram data.

        """

        if not mtd.doesExist("van"):
            if self.instrument == "DEMAND":
                HB3AAdjustSampleNorm(
                    Filename=filename,
                    OutputType="Detector",
                    NormaliseBy="None",
                    Grouping=self.grouping,
                    OutputWorkspace="van",
                )

            else:
                LoadWANDSCD(
                    Filename=filename,
                    Grouping=self.grouping,
                    OutputWorkspace="van",
                )

            if histo_name is not None:
                if mtd.doesExist(histo_name):
                    ws_name = "{}_van".format(histo_name)

                    ReplicateMD(
                        ShapeWorkspace=histo_name,
                        DataWorkspace="van",
                        OutputWorkspace=ws_name,
                    )

                    signal = mtd[ws_name].getSignalArray().copy()
                    mtd[ws_name].setSignalArray(signal * self.scale)

                    DivideMD(
                        LHSWorkspace=histo_name,
                        RHSWorkspace=ws_name,
                        OutputWorkspace=histo_name,
                    )

    def load_background(self, filename, histo_name=None):
        """
        Load a background file and scale to data.

        Parameters
        ----------
        filename : str
            Background file.
        histo_name : str
            Name of raw histogram data.

        """

        if not mtd.doesExist("bkg") and filename is not None:
            if self.instrument == "DEMAND":
                HB3AAdjustSampleNorm(
                    Filename=filename,
                    OutputType="Detector",
                    NormaliseBy="None",
                    Grouping=self.grouping,
                    OutputWorkspace="bkg",
                )
                run = mtd["bkg"].getExperimentInfo(0).run()
                scale = run().getProperty("time").value

            else:
                LoadWANDSCD(
                    Filename=filename,
                    Grouping=self.grouping,
                    OutputWorkspace="bkg",
                )
                run = mtd["bkg"].getExperimentInfo(0).run()
                scale = run.getProperty("duration").value

            if histo_name is not None:
                if mtd.doesExist(histo_name):
                    ws_name = "{}_bkg".format(histo_name)

                    if not mtd.doesExist(ws_name):
                        ReplicateMD(
                            ShapeWorkspace=histo_name,
                            DataWorkspace="bkg",
                            OutputWorkspace=ws_name,
                        )

                        self.set_goniometer(ws_name)

                        signal = mtd[ws_name].getSignalArray().copy()
                        mtd[ws_name].setSignalArray(
                            signal * self.scale / scale
                        )

    def normalize_to_hkl(self, ws, projections, extents, bins, symmetry=None):
        """
        Normalizae to binned hkl.

        Parameters
        ----------
        ws : str
            3D detector counts vs rotation index data.
        projections : list
            Projection axis vectors.
        extents : list
            Min/max pairs defining the bin center limits.
        bins : list
            Number of bins.
        symmetry : str, optional
            Laue point group. The default is None.

        """

        if mtd.doesExist(ws) and mtd.doesExist("van"):
            v0, v1, v2 = projections

            (Q0_min, Q0_max), (Q1_min, Q1_max), (Q2_min, Q2_max) = extents

            nQ0, nQ1, nQ2 = bins

            Q0_min, Q0_max, dQ0 = self.calculate_binning_from_bins(
                Q0_min, Q0_max, nQ0
            )

            Q1_min, Q1_max, dQ1 = self.calculate_binning_from_bins(
                Q1_min, Q1_max, nQ1
            )

            Q2_min, Q2_max, dQ2 = self.calculate_binning_from_bins(
                Q2_min, Q2_max, nQ2
            )

            bkg_ws = self.workspace_exists(ws + "_bkg")

            bkg_data = self.workspace_exists(ws + "_bkg_data")
            bkg_norm = self.workspace_exists(ws + "_bkg_norm")

            _data = self.workspace_exists(ws + "_data")
            _norm = self.workspace_exists(ws + "_norm")

            __data = self.workspace_exists(ws + "_bkg_data")
            __norm = self.workspace_exists(ws + "_bkg_norm")

            ConvertWANDSCDtoQ(
                InputWorkspace=ws,
                NormalisationWorkspace="van",
                UBWorkspace=ws,
                BackgroundWorkspace=bkg_ws,
                OutputWorkspace=ws + "_result",
                OutputDataWorkspace=ws + "_data",
                OutputNormalizationWorkspace=ws + "_norm",
                OutputBackgroundDataWorkspace=bkg_data,
                OutputBackgroundNormalizationWorkspace=bkg_norm,
                NormaliseBy="Time",
                Frame="HKL",
                Wavelength=self.wavelength,
                SymmetryOperations=symmetry,
                KeepTemporaryWorkspaces=True,
                TemporaryDataWorkspace=_data,
                TemporaryNormalizationWorkspace=_norm,
                TemporaryBackgroundDataWorkspace=__data,
                TemporaryBackgroundNormalizationWorkspace=__norm,
                Uproj=v0,
                Vproj=v1,
                Wproj=v2,
                BinningDim0=[Q0_min, Q0_max, nQ0],
                BinningDim1=[Q1_min, Q1_max, nQ1],
                BinningDim2=[Q2_min, Q2_max, nQ2],
            )


class LaueData(BaseDataModel):
    def __init__(self, instrument_config):
        super(LaueData, self).__init__(instrument_config)

        self.laue = True

        self.sa_cal = False
        self.flux_cal = False

        self.pc_bkg = None
        self.pc_ratio = 1.0

    def load_data(self, event_name, IPTS, runs, time_cut=None):
        """
        Load raw data into time-of-flight vs counts.

        Parameters
        ----------
        event_name : str
            Name of raw event_name data.
        IPTS : int
            Proposal number.
        runs : list, int
            List of run number(s).
        time_cut: float, optional
            Time cut off for faster loading.

        """

        filenames = self.file_names(IPTS, runs)

        preprocessed = self.time_offset is None and (
            self.elastic or self.grouping is not None
        )

        if preprocessed:
            LoadNexus(Filename=filenames, OutputWorkspace=event_name)
            x = mtd[event_name].extractX()[0]
            Rebin(
                InputWorkspace=event_name,
                Params=[x[0], x[-1], x[-1]],
                OutputWorkspace=event_name,
            )
        else:
            Load(
                Filename=filenames,
                OutputWorkspace=event_name,
                NumberOfBins=1,
                FilterByTimeStop=time_cut,
                FilterByTofMin=None,
                FilterByTofMax=None,
                LoadNexusInstrumentXML=True,
            )

        if type(runs) is list and mtd[event_name].isGroup():
            for run, ws in zip(runs, mtd[event_name].getNames()):
                mtd[ws].run()["run_number"] = run
        else:
            mtd[event_name].run()["run_number"] = runs

        if self.elastic and self.time_offset is not None:
            CopyInstrumentParameters(
                InputWorkspace=self.ref_inst, OutputWorkspace=event_name
            )

            CorelliCrossCorrelate(
                InputWorkspace=event_name,
                OutputWorkspace=event_name,
                TimingOffset=self.time_offset,
            )

        if not preprocessed and self.grouping is not None:
            c, r = list(map(int, self.grouping.split("x")))
            cols, rows = self.instrument_config["BankPixels"]

            PreprocessDetectorsToMD(
                InputWorkspace=event_name, OutputWorkspace="_detectors"
            )

            pattern = self.grouping_list("_detectors", cols, rows, 1, 1, c, r)

            GroupDetectors(
                InputWorkspace=event_name,
                GroupingPattern=pattern,
                OutputWorkspace=event_name,
            )

            CompressEvents(
                InputWorkspace=event_name, OutputWorkspace=event_name
            )

        self.monitor = mtd[event_name].run().getProtonCharge()

        if self.pc_bkg is not None and self.pc_bkg > 0:
            self.pc_ratio = self.monitor / self.pc_bkg

        self.set_goniometer(event_name)

    def get_monitor_ratio(self):
        return self.pc_ratio

    def grouping_list(self, ws, cols, rows, lite_c, lite_r, group_c, group_r):
        det_ids_flat = np.asarray(mtd[ws].column(5))
        n_per_bank = (cols // lite_c) * (rows // lite_r)
        if len(det_ids_flat) % n_per_bank != 0:
            raise ValueError(
                f"grouping_list: detector count {len(det_ids_flat)} is not "
                f"divisible by pixels-per-bank {n_per_bank} "
                f"(cols={cols}, rows={rows}, lite_c={lite_c}, lite_r={lite_r})"
            )
        det_map = det_ids_flat.reshape(-1, cols // lite_c, rows // lite_r)

        nb, nc, nr = det_map.shape

        gc = (np.arange(nc) // group_c).astype(np.int32)
        gr = (np.arange(nr) // group_r).astype(np.int32)

        ngc = (nc + group_c - 1) // group_c
        ngr = (nr + group_r - 1) // group_r

        group_id = (
            (np.arange(nb, dtype=np.int32)[:, None, None] * (ngc * ngr))
            + (gc[None, :, None] * ngr)
            + gr[None, None, :]
        ).ravel()

        det_ids = det_map.ravel()

        order = np.argsort(group_id, kind="stable")
        g_sorted = group_id[order]
        d_sorted = det_ids[order]

        starts = np.flatnonzero(np.r_[True, g_sorted[1:] != g_sorted[:-1]])
        ends = np.r_[starts[1:], g_sorted.size]

        parts = []
        for s, e in zip(starts, ends):
            parts.append("+".join(map(str, d_sorted[s:e])))

        detector_list = ",".join(parts)

        return detector_list

    def get_counting_rate(self, event_name):
        """
        Counting rate.

        Parameters
        ----------
        event_name : str
            Name of raw event_name data.

        Returns
        -------
        cntrt : float
            Counting rate in events per proton charge.

        """

        total_events = mtd[event_name].getNumberEvents()
        total_charge = mtd[event_name].run().getProperty("gd_prtn_chrg").value

        return total_events / total_charge

    def calculate_maximum_Q(self, scale=1):
        """
        Update maximum Q.

        """

        lamda_min = np.min(self.wavelength_band)

        self.Q_max = 4 * np.pi / lamda_min * np.sin(self.theta_max) / scale

    def apply_calibration(
        self,
        event_name,
        detector_calibration,
        tube_calibration=None,
        goniometer_calibration=None,
    ):
        """
        Apply detector calibration.

        Parameters
        ----------
        event_name : str
            Name of raw event_name data.
        detector_calibration : str
            Detector calibration as either .xml or .DetCal.
        tube_calibration : str, optional
            CORELLI-only tube calibration. The default is None.
        goniometer_calibration : str, optional
            Goniometer calibration as .xml. The default is None.

        """

        if tube_calibration is not None and self.grouping is None:
            if not mtd.doesExist("tube_table"):
                LoadNexus(
                    Filename=tube_calibration, OutputWorkspace="tube_table"
                )

            ApplyCalibration(
                Workspace=event_name, CalibrationTable="tube_table"
            )

        if detector_calibration is not None:
            if os.path.splitext(detector_calibration)[1] == ".xml":
                LoadParameterFile(
                    Workspace=event_name, Filename=detector_calibration
                )

            else:
                LoadIsawDetCal(
                    InputWorkspace=event_name, Filename=detector_calibration
                )

        if goniometer_calibration is not None:
            if os.path.splitext(goniometer_calibration)[1] == ".xml":
                setup_goniometer_calibration(
                    self.ref_inst, goniometer_calibration
                )
                axes = [a for a in self.gon_axis[:3] if a is not None]
                correct_goniometer(event_name, axes)

        if mtd.doesExist("sa") and not self.sa_cal:
            self.sa_cal = True
            self.apply_calibration(
                "sa",
                detector_calibration,
                tube_calibration,
                goniometer_calibration,
            )

        if mtd.doesExist("flux") and not self.flux_cal:
            self.flux_cal = True
            self.apply_calibration(
                "flux",
                detector_calibration,
                tube_calibration,
                goniometer_calibration,
            )

    def preprocess_detector_banks(self, bank):
        """
        Generate detector coordinates for each bank.

        Parameters
        ----------
        bank : str
            Bank-only event data.

        """

        if not mtd.doesExist(bank + "_dets"):
            PreprocessDetectorsToMD(
                InputWorkspace=bank, OutputWorkspace=bank + "_dets"
            )

    def preprocess_detectors(self, ws=None):
        """
        Generate detector coordinates.

        Parameters
        ----------
        event_name : str
            Workspace with instrument data.

        """

        if ws is None:
            ws = self.instrument

        if not mtd.doesExist("detectors") and mtd.doesExist(ws):
            try:
                ExtractMonitors(InputWorkspace=ws, DetectorWorkspace=ws)
            except RuntimeError:
                pass

            PreprocessDetectorsToMD(
                InputWorkspace=ws, OutputWorkspace="detectors"
            )

            two_theta = mtd["detectors"].column("TwoTheta")

            self.theta_max = 0.5 * np.max(two_theta)

            self.calculate_maximum_Q()

            if not mtd.doesExist("group"):
                CreateGroupingWorkspace(
                    InputWorkspace=ws,
                    GroupDetectorsBy="bank",
                    OutputWorkspace="group",
                )

    def mask_to_bank(self, event_name, bank_name):
        """
        Mask to bank

        Parameters
        ----------
        event_name : str
            Name of raw event_name data.
        bank_name : str
            Bank name.

        """

        bank_names = self._bank_component_names(event_name, bank_name)

        CropToComponent(
            InputWorkspace=event_name,
            OutputWorkspace=bank_name,
            ComponentNames=",".join(bank_names),
        )

        if self.instrument != "CORELLI":
            MaskBTP(
                Workspace=event_name,
                Instrument=self.instrument,
                Bank=bank_name.replace("bank", ""),
            )

    def _bank_component_names(self, event_name, bank_name):
        if self.instrument != "CORELLI":
            return [bank_name]

        prefix = bank_name.rstrip("0123456789")
        suffix = bank_name[len(prefix) :]

        if not suffix:
            return [bank_name]

        bank_no = int(suffix)
        instrument = mtd[event_name].getInstrument()

        bank_names = []
        for offset in (-1, 0, 1):
            component_name = f"{prefix}{bank_no + offset}"
            if bank_no + offset < 1:
                continue
            if instrument.getComponentByName(component_name) is not None:
                bank_names.append(component_name)

        return bank_names if len(bank_names) > 0 else [bank_name]

    def apply_mask(self, event_name, detector_mask, save=False):
        """
        Apply detector mask.

        Parameters
        ----------
        event_name : str
            Name of raw event_name data.
        detector_mask : str
            Detector mask as .xml.

        """

        grouping = self.grouping if self.grouping is not None else "1x1"

        c, r = list(map(int, grouping.split("x")))

        cols, rows = self.instrument_config["BankPixels"]

        if detector_mask is not None and not mtd.doesExist("mask"):
            LoadMask(
                Instrument=self.ref_inst,
                InputFile=detector_mask,
                OutputWorkspace="mask",
            )

            CloneWorkspace(
                InputWorkspace=self.instrument,
                OutputWorkspace="mask_lite",
            )

            PreprocessDetectorsToMD(
                InputWorkspace="mask", OutputWorkspace="_detectors"
            )

            pattern = self.grouping_list("_detectors", cols, rows, 1, 1, c, r)

            GroupDetectors(
                InputWorkspace="mask",
                GroupingPattern=pattern,
                OutputWorkspace="mask",
            )

            mtd["mask_lite"] *= 0

            ys = mtd["mask"].extractY()

            for i, y in enumerate(ys):
                mtd["mask_lite"].setY(i, y)

            for i, y in enumerate(mtd["mask_lite"].extractY()):
                if np.sum(y) > 0:
                    mtd["mask_lite"].setY(i, y * np.inf)

            RenameWorkspace(InputWorkspace="mask_lite", OutputWorkspace="mask")

            MaskDetectorsIf(
                InputWorkspace="mask",
                Mode="SelectIf",
                Operator="NotFinite",
                OutputWorkspace="mask",
            )

            ExtractMask(
                InputWorkspace="mask",
                UngroupDetectors=True,
                OutputWorkspace="mask",
            )

            if save:
                SaveNexus(Filename="/tmp/mask.nxs", InputWorkspace="mask")

        if mtd.doesExist("sa_mask"):
            MaskDetectors(Workspace=event_name, MaskedWorkspace="sa_mask")

        if mtd.doesExist("mask"):
            MaskDetectors(Workspace=event_name, MaskedWorkspace="mask")

    def convert_to_hkl(
        self, event_name, md_name, lorentz_corr=False, preproc_dets=None
    ):
        """
        Convert raw data to hkl.

        Parameters
        ----------
        event_name : str
            Name of raw event name data.
        md_name : str
            Name of Q-sample workspace.
        lorentz_corr : bool, optional
            Apply Lorentz correction. The default is False.
        preproc_dets: str, optional
            Preprocess detector information workspace.

        """

        if preproc_dets is None:
            self.preprocess_detectors(event_name)
            preproc_dets = "detectors"

        self.calculate_maximum_Q()

        if mtd.doesExist(event_name):
            hkl_min_vals, hkl_max_vals = self.get_hkl_limits(event_name)

            ConvertToMD(
                InputWorkspace=event_name,
                QDimensions="Q3D",
                dEAnalysisMode="Elastic",
                Q3DFrames="HKL",
                QConversionScales="HKL",
                LorentzCorrection=lorentz_corr,
                MinValues=hkl_min_vals,
                MaxValues=hkl_max_vals,
                OutputWorkspace=md_name,
                PreprocDetectorsWS=preproc_dets,
                SplitInto=2,
                MaxRecursionDepth=10,
            )

    def convert_to_Q_sample(
        self, event_name, md_name, lorentz_corr=False, preproc_dets=None
    ):
        """
        Convert raw data to Q-sample.

        Parameters
        ----------
        event_name : str
            Name of raw event name data.
        md_name : str
            Name of Q-sample workspace.
        lorentz_corr : bool, optional
            Apply Lorentz correction. The default is False.
        preproc_dets: str, optional
            Preprocess detector information workspace.

        """

        if preproc_dets is None:
            self.preprocess_detectors(event_name)
            preproc_dets = "detectors"

        self.calculate_maximum_Q()

        if mtd.doesExist(event_name):
            Q_min_vals, Q_max_vals = self.get_min_max_values()

            ConvertToMD(
                InputWorkspace=event_name,
                QDimensions="Q3D",
                dEAnalysisMode="Elastic",
                Q3DFrames="Q_sample",
                QConversionScales="Q in A^-1",
                LorentzCorrection=lorentz_corr,
                MinValues=Q_min_vals,
                MaxValues=Q_max_vals,
                OutputWorkspace=md_name,
                PreprocDetectorsWS=preproc_dets,
                SplitInto=2,
                MaxRecursionDepth=10,
            )

            RecalculateTrajectoriesExtents(
                InputWorkspace=md_name, OutputWorkspace=md_name
            )

    def convert_to_Q_lab(self, event_name, md_name, lorentz_corr=False):
        """
        Convert raw data to Q-lab.

        Parameters
        ----------
        event_name : str
            Name of raw event name data.
        md_name : str
            Name of Q-sample workspace.
        lorentz_corr : bool, optional
            Apply Lorentz correction. The default is False.

        """

        if mtd.doesExist(event_name):
            Q_min_vals, Q_max_vals = self.get_min_max_values()

            ConvertToMD(
                InputWorkspace=event_name,
                QDimensions="Q3D",
                dEAnalysisMode="Elastic",
                Q3DFrames="Q_lab",
                QConversionScales="Q in A^-1",
                LorentzCorrection=lorentz_corr,
                MinValues=Q_min_vals,
                MaxValues=Q_max_vals,
                OutputWorkspace=md_name,
                PreprocDetectorsWS="-",  # "detectors",
                SplitInto=2,
                MaxRecursionDepth=10,
            )

    def convert_to_TOF(self, event_name):
        ConvertUnits(
            InputWorkspace=event_name,
            OutputWorkspace=event_name,
            Target="TOF",
        )

    def absorption_correction(self, event_name, shapestl, angles, material):
        if shapestl is not None:
            ConvertUnits(
                InputWorkspace=event_name,
                OutputWorkspace=event_name,
                Target="Wavelength",
            )

            wl_min, wl_max = self.wavelength_band

            Rebin(
                InputWorkspace=event_name,
                Params=[wl_min, (wl_max - wl_min) / 100, wl_max],
                OutputWorkspace=event_name,
            )

            gon = mtd[event_name].run().getGoniometer()

            omega, chi, phi = gon.getEulerAngles("YZY")

            alpha, beta, gamma = angles

            LoadSampleShape(
                InputWorkspace=event_name,
                Filename=shapestl,
                Scale="mm",
                XDegrees=alpha,
                YDegrees=beta,
                ZDegrees=gamma,
                OutputWorkspace=event_name,
            )

            SetSample(
                InputWorkspace=event_name,
                Material=material,
            )

            SetGoniometer(
                Workspace=event_name,
                Axis0="{},0,1,0,1".format(omega),
                Axis1="{},0,0,1,1".format(chi),
                Axis2="{},0,1,0,1".format(phi),
            )

            MonteCarloAbsorption(
                InputWorkspace=event_name,
                SparseInstrument=True,
                NumberOfDetectorRows=10,
                NumberOfDetectorColumns=20,
                Interpolation="Linear",
                OutputWorkspace="absorption",
            )

            Divide(
                LHSWorkspace=event_name,
                RHSWorkspace="absorption",
                OutputWorkspace=event_name,
            )

    def load_generate_normalization(
        self, vanadium_file, flux_file, save=False
    ):
        """
        Load a vanadium file and generate normalization data.

        Parameters
        ----------
        vanadium_file : str
            Solid angle file.
        flux_file : str
            Flux file.

        """

        grouping = self.grouping if self.grouping is not None else "1x1"

        c, r = list(map(int, grouping.split("x")))

        cols, rows = self.instrument_config["BankPixels"]

        inst = mtd[self.instrument].getInstrument()

        n_det_inst = inst.getNumberDetectors()
        n_histo_inst = mtd[self.instrument].getNumberHistograms()

        n_det_inst //= cols // c * rows // r
        n_det_inst *= cols // c * rows // r

        if not mtd.doesExist("sa"):
            LoadNexus(Filename=vanadium_file, OutputWorkspace="sa_van")

            SetInstrumentParameter(
                Workspace="sa_van",
                ParameterName="tube-gap",
                ParameterType="Number",
                Value="0.00065",
            )

            RemoveLogs(Workspace="sa_van")

            MaskDetectorsIf(
                InputWorkspace="sa_van",
                Mode="DeselectIf",
                Operator="NotFinite",
                OutputWorkspace="sa_van",
            )

            inst = mtd["sa_van"].getInstrument()

            n_det_van = inst.getNumberDetectors()
            n_hist_van = mtd["sa_van"].getNumberHistograms()

            n_det_van //= cols // c * rows // r
            n_det_van *= cols // c * rows // r

            lite_mode = n_hist_van > n_histo_inst

            if lite_mode and n_hist_van == n_det_van:
                PreprocessDetectorsToMD(
                    InputWorkspace="sa_van", OutputWorkspace="_detectors"
                )

                pattern = self.grouping_list(
                    "_detectors", cols, rows, 1, 1, c, r
                )

                GroupDetectors(
                    InputWorkspace="sa_van",
                    GroupingPattern=pattern,
                    OutputWorkspace="sa_van",
                )

                ratio = 1
            else:
                ratio = max([n_histo_inst // n_hist_van, 1])

            cc = int(np.sqrt(ratio))
            rr = int(np.sqrt(ratio))

            ConvertUnits(
                InputWorkspace=self.instrument,
                Target="Momentum",
                OutputWorkspace="sa",
            )

            RebinToWorkspace(
                WorkspaceToRebin="sa",
                WorkspaceToMatch="sa_van",
                OutputWorkspace="sa",
                PreserveEvents=False,
            )

            PreprocessDetectorsToMD(
                InputWorkspace="sa", OutputWorkspace="_detectors"
            )

            pattern = self.grouping_list(
                "_detectors", cols, rows, c, r, cc, rr
            )

            GroupDetectors(
                InputWorkspace="sa",
                GroupingPattern=pattern,
                OutputWorkspace="sa",
            )

            ys = mtd["sa_van"].extractY()

            for i, y in enumerate(ys):
                mtd["sa"].setY(i, y)

            for i, y in enumerate(mtd["sa"].extractY()):
                if np.isclose(np.sum(y), 0):
                    mtd["sa"].setY(i, y * np.inf)

            DeleteWorkspace(Workspace="sa_van")

            MaskDetectorsIf(
                InputWorkspace="sa",
                Mode="SelectIf",
                Operator="NotFinite",
                OutputWorkspace="sa",
            )

            ExtractMask(
                InputWorkspace="sa",
                UngroupDetectors=True,
                OutputWorkspace="sa_mask",
            )

            if save:
                SaveNexus(Filename="/tmp/sa.nxs", InputWorkspace="sa")
                SaveNexus(
                    Filename="/tmp/sa_mask.nxs", InputWorkspace="sa_mask"
                )

            DeleteWorkspace(Workspace="_detectors")

        if not mtd.doesExist("flux"):
            LoadNexus(Filename=flux_file, OutputWorkspace="flux_van")

            RemoveLogs(Workspace="flux_van")

            ys = mtd["flux_van"].extractY()

            if ys.shape[0] > 1:
                MaskDetectorsIf(
                    InputWorkspace="flux_van",
                    Mode="DeselectIf",
                    Operator="NotFinite",
                    OutputWorkspace="flux_van",
                )

            ConvertToHistogram(
                InputWorkspace=self.instrument,
                OutputWorkspace="flux",
            )

            ConvertToHistogram(
                InputWorkspace="flux_van",
                OutputWorkspace="flux_van",
            )

            CreateGroupingWorkspace(
                InputWorkspace=self.instrument,
                GroupDetectorsBy="bank",
                OutputWorkspace="banks",
            )

            GroupDetectors(
                InputWorkspace="flux",
                OutputWorkspace="flux",
                PreserveEvents=False,
                CopyGroupingFromWorkspace="banks",
            )

            DeleteWorkspace(Workspace="banks")

            ConvertUnits(
                InputWorkspace="flux",
                Target="Momentum",
                OutputWorkspace="flux",
            )

            RebinToWorkspace(
                WorkspaceToRebin="flux",
                WorkspaceToMatch="flux_van",
                OutputWorkspace="flux",
                PreserveEvents=False,
            )

            ys = mtd["flux_van"].extractY()
            nos = mtd["flux"].getSpectrumNumbers()

            if ys.shape[0] == 1:
                y = ys[0]
                for i in range(len(nos)):
                    mtd["flux"].setY(i, y)
            else:
                index_map = {spec: i for i, spec in enumerate(nos)}

                nos_van = mtd["flux_van"].getSpectrumNumbers()
                matched = set()
                for spec, y in zip(nos_van, ys):
                    i = index_map.get(spec)
                    if i is None:
                        continue
                    mtd["flux"].setY(i, y)
                    matched.add(i)

                for i in range(len(nos)):
                    if i not in matched:
                        mtd["flux"].setY(
                            i, np.zeros(mtd["flux"].readY(i).size)
                        )

            for i, y in enumerate(mtd["flux"].extractY()):
                if np.isclose(np.sum(y), 0):
                    mtd["flux"].setY(i, y * np.inf)

            DeleteWorkspace(Workspace="flux_van")

            MaskDetectorsIf(
                InputWorkspace="flux",
                Mode="SelectIf",
                Operator="NotFinite",
                OutputWorkspace="flux",
            )

            if save:
                SaveNexus(Filename="/tmp/flux.nxs", InputWorkspace="flux")

            self.k_min = mtd["flux"].getXDimension().getMinimum()
            self.k_max = mtd["flux"].getXDimension().getMaximum()

            self.wavelength_band = [
                2 * np.pi / self.k_max,
                2 * np.pi / self.k_min,
            ]

    def crop_for_normalization(self, event_name, tolerance=1e-2):
        """
        Convert units to momentum and crop to momentum band.

        event_name : str
            Name of raw event data.
        factor : float
            Compression tolerance.

        """

        if mtd.doesExist(event_name):
            ConvertUnits(
                InputWorkspace=event_name,
                OutputWorkspace=event_name,
                Target="Momentum",
            )

            CropWorkspaceForMDNorm(
                InputWorkspace=event_name,
                XMin=self.k_min,
                XMax=self.k_max,
                OutputWorkspace=event_name,
            )

            Rebin(
                InputWorkspace=event_name,
                Params=[self.k_min, self.k_max, self.k_max],
                OutputWorkspace=event_name,
                PreserveEvents=True,
            )

            CompressEvents(
                InputWorkspace=event_name,
                OutputWorkspace=event_name,
                Tolerance=tolerance,
            )

    def load_background(
        self,
        filename,
        event_name,
        detector_calibration=None,
        tube_calibration=None,
        save=False,
        remove=False,
    ):
        """
        Load a background file and scale to data.

        Parameters
        ----------
        filename : str
            Background file.
        event_name : str
            Name of raw event data.
        remove : bool
            Delete raw background workspace.

        """

        grouping = self.grouping if self.grouping is not None else "1x1"

        c, r = list(map(int, grouping.split("x")))

        cols, rows = self.instrument_config["BankPixels"]

        inst = mtd[self.instrument].getInstrument()

        n_det_inst = inst.getNumberDetectors()
        n_histo_inst = mtd[self.instrument].getNumberHistograms()

        n_det_inst //= cols // c * rows // r
        n_det_inst *= cols // c * rows // r

        guard_ws = "bkg_md" if remove else "bkg"

        if not mtd.doesExist(guard_ws) and filename is not None:
            Load(
                Filename=filename,
                OutputWorkspace="bkg",
                LoadNexusInstrumentXML=True,
            )

            pc_bkg = mtd["bkg"].run().getProperty("gd_prtn_chrg").value
            self.pc_bkg = pc_bkg

            target = mtd["bkg"].getAxis(0).getUnit().name()

            ConvertUnits(
                InputWorkspace=self.instrument,
                Target="TOF" if target == "Time-of-flight" else target,
                OutputWorkspace="bkg_lite",
            )

            RebinToWorkspace(
                WorkspaceToRebin="bkg_lite",
                WorkspaceToMatch="bkg",
                OutputWorkspace="bkg_lite",
                PreserveEvents=False,
            )

            # GroupDetectors needs common bins; a background stored in a
            # non-TOF unit (e.g. ragged d-spacing events) leaves them ragged.
            # bkg_lite only carries zeros, so a single common bin suffices.
            if not mtd["bkg_lite"].isCommonBins():
                x = mtd["bkg"].extractX()
                x_min, x_max = np.nanmin(x), np.nanmax(x)
                Rebin(
                    InputWorkspace="bkg_lite",
                    OutputWorkspace="bkg_lite",
                    Params=[x_min, x_max - x_min, x_max],
                    PreserveEvents=False,
                )

            inst = mtd["bkg"].getInstrument()

            n_det_van = inst.getNumberDetectors()
            n_hist_van = mtd["bkg"].getNumberHistograms()

            n_det_van //= cols // c * rows // r
            n_det_van *= cols // c * rows // r

            lite_mode = n_hist_van > n_histo_inst

            if lite_mode and n_hist_van == n_det_van:
                PreprocessDetectorsToMD(
                    InputWorkspace="bkg", OutputWorkspace="_detectors"
                )

                pattern = self.grouping_list(
                    "_detectors", cols, rows, 1, 1, c, r
                )

                GroupDetectors(
                    InputWorkspace="bkg",
                    GroupingPattern=pattern,
                    OutputWorkspace="bkg",
                )

                ratio = 1
            else:
                ratio = max([n_histo_inst // n_hist_van, 1])

            cc = int(np.sqrt(ratio))
            rr = int(np.sqrt(ratio))

            PreprocessDetectorsToMD(
                InputWorkspace="bkg_lite", OutputWorkspace="_detectors"
            )

            pattern = self.grouping_list(
                "_detectors", cols, rows, c, r, cc, rr
            )

            GroupDetectors(
                InputWorkspace="bkg_lite",
                GroupingPattern=pattern,
                OutputWorkspace="bkg_lite",
            )

            ConvertToEventWorkspace(
                InputWorkspace="bkg_lite", OutputWorkspace="bkg_lite"
            )

            Plus(
                LHSWorkspace="bkg_lite",
                RHSWorkspace="bkg",
                OutputWorkspace="bkg",
            )

            DeleteWorkspace(Workspace="bkg_lite")

            ConvertUnits(
                InputWorkspace="bkg",
                OutputWorkspace="bkg",
                Target="TOF",
            )

            self.apply_calibration(
                "bkg", detector_calibration, tube_calibration
            )

            for ws in ["mask", "sa_mask"]:
                if mtd.doesExist(ws):
                    PreprocessDetectorsToMD(
                        InputWorkspace=ws, OutputWorkspace="_detectors"
                    )

                    pattern = self.grouping_list(
                        "_detectors", cols, rows, c, r, cc, rr
                    )

                    GroupDetectors(
                        InputWorkspace=ws,
                        GroupingPattern=pattern,
                        OutputWorkspace="mask_bkg",
                    )

                    for i, y in enumerate(mtd["mask_bkg"].extractY()):
                        if np.sum(y) > 0:
                            mtd["mask_bkg"].setY(i, y * np.inf)

                    MaskDetectorsIf(
                        InputWorkspace="mask_bkg",
                        Mode="SelectIf",
                        Operator="NotFinite",
                        OutputWorkspace="mask_bkg",
                    )

                    MaskDetectors(Workspace="bkg", MaskedWorkspace="mask_bkg")

                    DeleteWorkspace(Workspace="mask_bkg")

            self.crop_for_normalization("bkg", 1e-1)

            mtd["bkg"].run()["gd_prtn_chrg"] = pc_bkg

            if not mtd["bkg"].run().hasProperty("NormalizationFactor"):
                NormaliseByCurrent(InputWorkspace="bkg", OutputWorkspace="bkg")

            CreateSingleValuedWorkspace(
                DataValue=pc_bkg, OutputWorkspace="pc_scale"
            )

            Multiply(
                LHSWorkspace="bkg",
                RHSWorkspace="pc_scale",
                OutputWorkspace="bkg",
            )

            DeleteWorkspace(Workspace="pc_scale")

            mtd["bkg"].run()["NormalizationFactor"] = pc_bkg
            mtd["bkg"].run()["gd_prtn_chrg"] = pc_bkg

            self.convert_to_Q_lab("bkg", "bkg_md")

            if save:
                SaveNexus(Filename="/tmp/bkg.nxs", InputWorkspace="bkg")

            if remove:
                DeleteWorkspace(Workspace="bkg")

        self.delete_workspace("_detectors")

    def background_scale(self, event_name):
        """
        Scale of the reference background to events, the ratio of their
        proton charges, as in `subtract_background`.

        Parameters
        ----------
        event_name : str
            Name of the events.

        Returns
        -------
        scale : float or None
            The scale, or None without a reference background.

        """

        if not mtd.doesExist("bkg") or not mtd.doesExist(event_name):
            return None

        pc_bkg = getattr(self, "pc_bkg", np.nan)
        if not (np.isfinite(pc_bkg) and pc_bkg > 0):
            return None

        return mtd[event_name].run().getProtonCharge() / pc_bkg

    def subtract_background(self, event_name):
        if not mtd.doesExist("bkg") or not mtd.doesExist(event_name):
            return

        pc_signal = mtd[event_name].run().getProtonCharge()
        pc_bkg = self.pc_bkg

        if not (np.isfinite(pc_bkg) and pc_bkg > 0):
            return

        ratio = pc_signal / pc_bkg

        CreateSingleValuedWorkspace(
            DataValue=ratio, OutputWorkspace="pc_ratio"
        )

        Multiply(
            LHSWorkspace="bkg",
            RHSWorkspace="pc_ratio",
            OutputWorkspace="bkg_scaled",
        )

        DeleteWorkspace(Workspace="pc_ratio")

        sub_name = event_name + "_sub"

        Minus(
            LHSWorkspace=event_name,
            RHSWorkspace="bkg_scaled",
            OutputWorkspace=sub_name,
            AllowDifferentNumberSpectra=True,
        )

        DeleteWorkspace(Workspace="bkg_scaled")

        self.crop_for_normalization(sub_name)

    def normalize_to_hkl(
        self, md, projections, extents, bins, symmetry=None, zero=False
    ):
        """
        Normalize to binned hkl.

        Parameters
        ----------
        md : str
            3D Q-sample data.
        projections : list
            Projection axis vectors.
        extents : list
            Min/max pairs defining the bin center limits.
        bins : list
            Number of bins.
        symmetry : str, optional
            Laue point group. The default is None.
        zero : bool, optional
            Discard the normalized result, keeping data/norm at zero. Used
            when the projection axes could not be derived (e.g. a
            MillerIndex that is not elastically reachable). The default is
            False.

        """

        if mtd.doesExist(md) and mtd.doesExist("sa") and mtd.doesExist("flux"):
            v0, v1, v2 = projections

            (Q0_min, Q0_max), (Q1_min, Q1_max), (Q2_min, Q2_max) = extents

            nQ0, nQ1, nQ2 = bins

            Q0_min, Q0_max, dQ0 = self.calculate_binning_from_bins(
                Q0_min, Q0_max, nQ0
            )

            Q1_min, Q1_max, dQ1 = self.calculate_binning_from_bins(
                Q1_min, Q1_max, nQ1
            )

            Q2_min, Q2_max, dQ2 = self.calculate_binning_from_bins(
                Q2_min, Q2_max, nQ2
            )

            bkg_ws = self.workspace_exists("bkg_md")

            bkg_data = md + "_bkg_data" if mtd.doesExist("bkg_md") else None
            bkg_norm = md + "_bkg_norm" if mtd.doesExist("bkg_md") else None

            _data = self.workspace_exists(md + "_data")
            _norm = self.workspace_exists(md + "_norm")

            __data = self.workspace_exists(md + "_bkg_data")
            __norm = self.workspace_exists(md + "_bkg_norm")

            MDNorm(
                InputWorkspace=md,
                SolidAngleWorkspace="sa",
                FluxWorkspace="flux",
                BackgroundWorkspace=bkg_ws,
                QDimension0=v0,
                QDimension1=v1,
                QDimension2=v2,
                Dimension0Name="QDimension0",
                Dimension1Name="QDimension1",
                Dimension2Name="QDimension2",
                Dimension0Binning=[Q0_min, dQ0, Q0_max],
                Dimension1Binning=[Q1_min, dQ1, Q1_max],
                Dimension2Binning=[Q2_min, dQ2, Q2_max],
                SymmetryOperations=symmetry,
                TemporaryDataWorkspace=_data,
                TemporaryNormalizationWorkspace=_norm,
                TemporaryBackgroundDataWorkspace=__data,
                TemporaryBackgroundNormalizationWorkspace=__norm,
                OutputWorkspace=md + "_result",
                OutputDataWorkspace=md + "_data",
                OutputNormalizationWorkspace=md + "_norm",
                OutputBackgroundDataWorkspace=bkg_data,
                OutputBackgroundNormalizationWorkspace=bkg_norm,
            )

            if zero:
                mtd[md + "_data"] *= 0
                mtd[md + "_norm"] *= 0

    def filter_events(self, ws, run, runs):
        """
        Split workspaces according to log.
        If no splitting, index according to run number.

        Parameters
        ----------
        ws : str
            Workspace to split.
        run : int
            Run number.
        runs : list
            All run numbers

        Returns
        -------
        indices : list, str
            Split index.
        workspaces : list, float
            Split workspace.

        """

        if mtd.doesExist("split"):
            if mtd["split"].rowCount() > 0:
                FilterEvents(
                    InputWorkspace=ws,
                    SplitterWorkspace="split",
                    InformationWorkspace="info",
                    OutputWorkspaceBaseName=ws + "_split",
                    GroupWorkspaces=True,
                    CorrectionToSample="Elastic",
                )

                workspaces = list(mtd[ws + "_split"].getNames())
                indices = [int(ws.split("_")[-1]) for ws in workspaces]

            else:
                return [], []

        else:
            workspaces = [ws]
            indices = [runs.index(run)]

        return indices, workspaces
