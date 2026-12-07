import os
import sys

directory = os.path.dirname(os.path.realpath(__file__))
sys.path.append(directory)

directory = os.path.abspath(os.path.join(directory, "../.."))
sys.path.append(directory)

import pprint

import numpy as np

from garnet.utilities.reflections import AbsorptionCorrection, Peaks
from garnet.utilities.refinement import NuclearStructureRefinement
from garnet.utilities.macromolecular import Macromolecular
from garnet.utilities.absorption import attenuation_coefficient

from garnet.reduction.plan import ReductionPlan
from garnet.reduction.integration import Integration
from garnet.reduction.crystallography import (
    space_groups,
    space_point,
    mantid_to_gemmi,
)


class StructureAnalysis:
    def __init__(self, config, filename, plan=None):
        defaults = {
            "ExtinctionModel": "SHELX",
            "ChemicalFormula": "Yb3-Al5-O12",
            "ZParameter": 8,
            "UVector": [0, 0, 1],
            "VVector": [1, 0, 0],
            "ThicknessWidthHeight": [0, 0, 0],
            "Refine": True,
            "WavelengthCorrection": False,
            "ControlSoftware": "EPICS",
            "Intensity": "3D",
        }

        defaults.update(config)

        assert os.path.exists(filename)

        self.filename = filename

        space_group = defaults.get("SpaceGroup")
        point_group = None
        if space_group is not None:
            space_group = space_group.replace(" ", "")
            point_group = space_point.get(space_group)
            space_group = space_groups.get(space_group)

        self.space_group = space_group
        self.point_group = point_group

        self.sites = defaults.get("Sites")
        self.twin_laws = defaults.get("TwinLaws")
        self.hkl_transform = defaults.get("HKLTransform")
        self.ext_model = defaults.get("ExtinctionModel")
        self.intensity = defaults.get("Intensity")

        self.refine_abs = False
        if self.space_group is not None and self.sites is not None:
            self.refine_abs = defaults.get("Refine")

        self.refine_lam = bool(defaults.get("WavelengthCorrection"))

        # factor by which the refined absorption ellipsoid's volume may
        # differ from the sample's given volume (one standard deviation of
        # a log-normal prior); None leaves the volume free
        self.volume_tolerance = defaults.get("VolumeTolerance")

        self.chemical_formula = defaults.get("ChemicalFormula")
        self.z = defaults.get("ZParameter")
        self.uvector = defaults.get("UVector")
        self.vvector = defaults.get("VVector")

        parameters = defaults.get("ThicknessWidthHeight")
        if type(parameters) is not list:
            parameters = [parameters] * 3
        self.parameters = parameters

        self.plan = plan
        self.control_software = defaults.get("ControlSoftware")

        self.mu = 0.0
        self.transmission = None
        self.correction_type = "none"

        self.load_peaks()

        if self.space_group is not None and self.sites is not None:
            self.peaks.remove_forbidden_reflections(
                self.cell,
                self.space_group,
                self.sites,
                twin_laws=self.twin_laws,
            )

        apply_corr = False
        if not self.refine_abs:
            apply_corr = (
                bool(self.chemical_formula)
                and (np.array(self.parameters) > 0).all()
            )

        if apply_corr:
            self.apply_correction()

        if self.refine_abs:
            self.refimenent()

        self.save_peaks()
        self.save_mtz()

    def save_mtz(self):
        print(self.space_group)
        if self.space_group is not None:
            filename = os.path.splitext(self.filename)[0] + ".mtz"
            sg = mantid_to_gemmi.get(self.space_group.replace(" ", ""))
            if sg is not None:
                mm = Macromolecular("peaks")
                mm.write_mtz(filename, space_group=sg)
            else:
                print("Invalid MTZ space group")
        else:
            print("Provide space group for MTZ")

    def load_peaks(self):
        self.peaks = Peaks(
            "peaks",
            self.filename,
            None,
            self.point_group,
            HKLTransform=self.hkl_transform,
            intensity=self.intensity,
        )
        self.peaks.load_peaks()
        self.cell = self.peaks.get_cell()

    def save_peaks(self):
        crystal_size = None
        if (np.array(self.parameters) > 0).all():
            crystal_size = self.parameters

        self.peaks.save_peaks(
            mu=self.mu,
            transmission=self.transmission,
            correction_type=self.correction_type,
            control_software=self.control_software,
            crystal_size=crystal_size,
        )

    def apply_correction(self):
        if (np.array(self.parameters) > 0).all():
            abs_correc = AbsorptionCorrection(
                "peaks",
                self.chemical_formula,
                self.z,
                u_vector=self.uvector,
                v_vector=self.vvector,
                params=self.parameters,
                filename=self.filename,
            )
            self.mu = abs_correc.mu
            self.transmission = abs_correc.T
            self.correction_type = "ellipsoid"

    def refimenent(self, n_iter=10):
        nuclear = NuclearStructureRefinement(
            self.cell,
            self.space_group,
            self.sites,
            self.filename,
            self.parameters,
            twin_laws=self.twin_laws,
            u_vector=self.uvector,
            v_vector=self.vvector,
        )
        nuclear.extract_info()
        nuclear.refine(
            n_iter=n_iter,
            abs_corr=self.refine_abs,
            norm_corr=self.refine_lam,
            ext_model=self.ext_model,
            volume_tolerance=self.volume_tolerance,
        )
        nuclear.plot_result()
        nuclear.plot_sample_shape()

        self.uvector = nuclear.uvector
        self.vvector = nuclear.vvector
        self.parameters = nuclear.parameters
        self.chemical_formula, self.z = nuclear.chemical_formula_z_parameter()

        # as corrected for, at 1.8 Angstroms
        self.mu = float(attenuation_coefficient(nuclear.material, 1.8)[0])
        self.correction_type = "ellipsoid (refined)"


if __name__ == "__main__":
    filename = sys.argv[1]

    rp = ReductionPlan()
    rp.load_plan(filename)
    params = rp.plan

    inst = Integration(params)

    config = {}
    if params.get("Sample") is not None:
        config.update(params["Sample"])
    if params.get("Material") is not None:
        config.update(params["Material"])
    if params.get("Integration") is not None:
        config.update(params["Integration"])
    config["VanadiumFile"] = params.get("VanadiumFile")
    config["FluxFile"] = params.get("FluxFile")
    pprint.pp(config)

    StructureAnalysis(
        config, inst.get_file(inst.get_output_file(), ""), params
    )
