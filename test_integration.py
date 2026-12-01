#!/usr/bin/env python3
"""
test_integration.py

Tests d'integration logicielle pour convergence.py,
extend_ring_singularity.py et measure_spin_effect.py.

Limite conservee : les deux raccordements physiques restent
volontairement en NotImplementedError. Ces tests verifient
l'integration logicielle, pas le comportement du modele
Kerr-Madelung-Bohm. Les solveurs reels sont remplaces ici
par des solveurs factices a convergence connue.
"""

import csv
import json
import math
import tempfile
import unittest
from pathlib import Path

from convergence import convergence_study
from extend_ring_singularity import (
    InteriorDomainConfig,
    compute_kerr_interior_invariants,
    evaluate_interior_point,
    export_interior_report,
    run_interior_quantum_extension,
    validate_config as validate_interior_config,
)
from extend_ring_singularity import main as main_ring
from measure_spin_effect import (
    SweepConfig,
    attach_schwarzschild_deltas,
    compute_kerr_kinematics,
    evaluate_single_spin,
    export_results,
    run_existing_quantum_pipeline,
    validate_config as validate_spin_config,
)
from measure_spin_effect import main as main_spin

# =====================================================================
# Solveurs factices a convergence d'ordre 1 connue
# =====================================================================

def _mock_interior_solver(cfg, chi, theta, r_start, r_end, resolution):
    factor = cfg.base_resolution / resolution
    return {
        "omega_conf_min": 0.10 + 0.02 * factor,
        "omega_conf_max": 0.50 + 0.02 * factor,
        "q_conf_asymptotic": 1.00 + 0.04 * factor,
        "tau_eff_interior": 2.00 + 0.08 * factor,
        "ds_eff_dsigma_exponent": -0.50 + 0.02 * factor,
        "is_cauchy_regular": True,
    }

def _mock_spin_solver(cfg, chi, geom, resolution):
    factor = cfg.base_resolution / resolution
    return {
        "q_conf_min": -0.50 + 0.02 * factor,
        "q_conf_max": 0.50 + 0.02 * factor,
        "q_sign_changes": 2,
        "reflection_transmission_ratio": 0.80 + 0.04 * factor,
        "tau_eff_to_inner_margin": 3.00 + 0.08 * factor,
    }

def _mock_spin_bad_sign(cfg, chi, geom, resolution):
    result = _mock_spin_solver(cfg, chi, geom, resolution)
    result["q_sign_changes"] = -1
    return result

def _mock_interior_missing_key(cfg, chi, theta, r_start, r_end, resolution):
    return {"omega_conf_min": 1.0}

def _mock_interior_cauchy_instable(cfg, chi, theta, r_start, r_end, resolution):
    result = _mock_interior_solver(cfg, chi, theta, r_start, r_end, resolution)
    result["is_cauchy_regular"] = resolution == 100
    return result

def _mock_spin_sign_instable(cfg, chi, geom, resolution):
    result = _mock_spin_solver(cfg, chi, geom, resolution)
    result["q_sign_changes"] = {100: 0, 200: 1, 400: 1}[resolution]
    return result

def _mock_spin_sans_tau_si_chi_zero(cfg, chi, geom, resolution):
    result = _mock_spin_solver(cfg, chi, geom, resolution)
    if math.isclose(chi, 0.0, abs_tol=1e-12):
        del result["tau_eff_to_inner_margin"]
    return result

class _CompteurAppels:
    def __init__(self, fn):
        self.fn = fn
        self.appels = []

    def __call__(self, *args, **kwargs):
        self.appels.append(args)
        return self.fn(*args, **kwargs)

# =====================================================================
# convergence_study
# =====================================================================

class TestConvergenceStudy(unittest.TestCase):
    def test_ordre_table(self):
        cas = [
            ([1.0, 1.25, 1.375], 1.0, 1.5,
             "converging_but_tolerance_not_reached"),
            ([0.04, 0.01, 0.0025], 2.0, 0.0,
             "relative_error_not_defined"),
            ([1.0001, 1.00001, 1.000001], 3.321928094887362, 1.0,
             "converged_within_requested_tolerance"),
        ]
        for valeurs, ordre, extrapolee, statut in cas:
            with self.subTest(valeurs=valeurs):
                out = convergence_study(valeurs)
                self.assertAlmostEqual(out["observed_order"], ordre)
                self.assertAlmostEqual(
                    out["richardson_extrapolated_value"], extrapolee
                )
                self.assertEqual(out["convergence_status"], statut)

    def test_ratio_raffinement_3(self):
        out = convergence_study([0.0, 0.09, 0.12], refinement_ratio=3.0)
        self.assertAlmostEqual(out["observed_order"], 1.0)
        self.assertAlmostEqual(out["richardson_extrapolated_value"], 0.135)
        self.assertAlmostEqual(out["fine_grid_error_estimate"], 0.015)

    def test_tolerance_parametre(self):
        out = convergence_study([1.0, 1.25, 1.375], tolerance=0.2)
        self.assertEqual(
            out["convergence_status"],
            "converged_within_requested_tolerance",
        )

    def test_utilise_les_trois_dernieres(self):
        out = convergence_study([999.0, 0.04, 0.01, 0.0025])
        self.assertAlmostEqual(out["richardson_extrapolated_value"], 0.0)
        self.assertEqual(
            out["convergence_status"], "relative_error_not_defined"
        )

    def test_ne_modifie_pas_la_liste(self):
        valeurs = [1.0, 1.25, 1.375]
        copie = list(valeurs)
        convergence_study(valeurs)
        self.assertEqual(valeurs, copie)

    def test_oscillatoire(self):
        out = convergence_study([0.0, 1.0, 0.0])
        self.assertEqual(
            out["convergence_status"], "oscillatory_non_monotonic"
        )
        self.assertIsNone(out["observed_order"])

    def test_divergent(self):
        out = convergence_study([0.0, 1.0, 3.0])
        self.assertAlmostEqual(out["observed_order"], -1.0)
        self.assertEqual(
            out["convergence_status"],
            "not_convergent_or_non_asymptotic",
        )

    def test_sature_stable(self):
        out = convergence_study([2.0, 2.0, 2.0])
        self.assertEqual(out["convergence_status"], "saturated_or_stable")
        self.assertAlmostEqual(out["richardson_extrapolated_value"], 2.0)
        self.assertAlmostEqual(out["fine_grid_error_estimate"], 0.0)

    def test_sature_un_seul_cote(self):
        out = convergence_study([1.0, 1.0, 1.0001])
        self.assertEqual(
            out["convergence_status"], "saturated_or_not_assessable"
        )

    def test_non_fini(self):
        for valeurs in (
            [1.0, float("nan"), 2.0],
            [1.0, float("inf"), 2.0],
            [True, 1.0, 2.0],
        ):
            with self.subTest(valeurs=valeurs):
                out = convergence_study(valeurs)
                self.assertEqual(
                    out["convergence_status"],
                    "not_assessable_non_finite_value",
                )

    def test_validation(self):
        with self.assertRaises(ValueError):
            convergence_study([1.0, 2.0])
        with self.assertRaises(ValueError):
            convergence_study([1.0, 2.0, 3.0], refinement_ratio=1.0)
        with self.assertRaises(ValueError):
            convergence_study(
                [1.0, 2.0, 3.0], refinement_ratio=float("inf")
            )
        with self.assertRaises(ValueError):
            convergence_study([1.0, 2.0, 3.0], refinement_ratio=True)
        with self.assertRaises(ValueError):
            convergence_study([1.0, 2.0, 3.0], tolerance=0.0)
        with self.assertRaises(ValueError):
            convergence_study([1.0, 2.0, 3.0], tolerance=-1.0)

# =====================================================================
# Geometrie de Kerr
# =====================================================================

class TestKerrGeometry(unittest.TestCase):
    def test_invariants_schwarzschild(self):
        inv = compute_kerr_interior_invariants(1.0, 0.0, 2.0, math.pi / 2.0)
        self.assertAlmostEqual(inv["sigma"], 4.0)
        self.assertAlmostEqual(inv["delta"], 0.0)
        self.assertAlmostEqual(inv["kretschmann"], 0.75)

    def test_invariants_sigma_nul_equateur(self):
        inv = compute_kerr_interior_invariants(1.0, 0.5, 0.0, math.pi / 2.0)
        self.assertAlmostEqual(inv["sigma"], 0.0)
        self.assertTrue(math.isinf(inv["kretschmann"]))

    def test_invariants_sigma_non_nul_hors_equateur(self):
        inv = compute_kerr_interior_invariants(1.0, 0.5, 0.0, 0.0)
        self.assertAlmostEqual(inv["sigma"], 0.25)
        self.assertTrue(math.isfinite(inv["kretschmann"]))

    def test_invariants_delta_interieur(self):
        inv = compute_kerr_interior_invariants(1.0, 0.5, 1.0, math.pi / 2.0)
        self.assertAlmostEqual(inv["delta"], -0.75)

    def test_invariants_validation(self):
        with self.assertRaises(ValueError):
            compute_kerr_interior_invariants(1.0, 1.0, 1.0, math.pi / 2.0)
        with self.assertRaises(ValueError):
            compute_kerr_interior_invariants(1.0, 0.5, -1.0, math.pi / 2.0)
        with self.assertRaises(ValueError):
            compute_kerr_interior_invariants(1.0, 0.5, 1.0, -0.1)
        with self.assertRaises(ValueError):
            compute_kerr_interior_invariants(1.0, 0.5, 1.0, math.pi + 0.1)
        # Bords autorises.
        compute_kerr_interior_invariants(1.0, 0.5, 1.0, 0.0)
        compute_kerr_interior_invariants(1.0, 0.5, 1.0, math.pi)

    def test_kinematics_schwarzschild(self):
        geom = compute_kerr_kinematics(1.0, 0.0, 0.5, 1)
        self.assertAlmostEqual(geom["r_plus"], 2.0)
        self.assertIsNone(geom["r_minus"])
        self.assertAlmostEqual(geom["omega_plus"], 0.0)
        self.assertAlmostEqual(geom["kappa_plus"], 0.25)
        self.assertIsNone(geom["omega_minus"])
        self.assertIsNone(geom["kappa_minus"])
        self.assertIsNone(geom["kappa_minus_abs"])
        self.assertAlmostEqual(geom["omega_rel_plus"], 0.5)

    def test_kinematics_kerr_chi_05(self):
        geom = compute_kerr_kinematics(1.0, 0.5, 0.5, 1)
        self.assertAlmostEqual(geom["r_plus"], 1.8660254037844386)
        self.assertAlmostEqual(geom["r_minus"], 0.1339745962155614)
        self.assertAlmostEqual(geom["omega_plus"], 0.1339745962155614)
        self.assertAlmostEqual(geom["kappa_plus"], 0.2320508075688773)
        self.assertAlmostEqual(geom["omega_minus"], 1.8660254037844386)
        self.assertAlmostEqual(geom["kappa_minus_abs"], 3.2320508075688772)
        self.assertLess(geom["kappa_minus"], 0.0)
        self.assertAlmostEqual(
            geom["kappa_minus_abs"], -geom["kappa_minus"]
        )

    def test_kinematics_identites_chi_099(self):
        chi = 0.99
        geom = compute_kerr_kinematics(1.0, chi, 0.5, 1)
        self.assertAlmostEqual(geom["r_plus"] + geom["r_minus"], 2.0)
        self.assertAlmostEqual(geom["r_plus"] * geom["r_minus"], chi ** 2)

# =====================================================================
# Raccordements physiques : doivent rester en NotImplementedError
# =====================================================================

class TestStubsStayNotImplemented(unittest.TestCase):
    def test_extend_stub(self):
        cfg = InteriorDomainConfig()
        with self.assertRaises(NotImplementedError):
            run_interior_quantum_extension(
                cfg, 0.5, math.pi / 2.0, 0.1, 1e-5, 100
            )

    def test_spin_stub(self):
        cfg = SweepConfig()
        with self.assertRaises(NotImplementedError):
            run_existing_quantum_pipeline(cfg, 0.5, {}, 100)

    def test_main_ring_sans_solveur(self):
        with self.assertRaises(NotImplementedError):
            main_ring()

    def test_main_spin_sans_solveur(self):
        with self.assertRaises(NotImplementedError):
            main_spin()

# =====================================================================
# extend_ring_singularity avec solveur factice
# =====================================================================

class TestInteriorEvaluation(unittest.TestCase):
    def test_mock_converge_ordre_1(self):
        cfg = InteriorDomainConfig(base_resolution=100)
        rec = evaluate_interior_point(
            cfg, 0.5, math.pi / 2.0, _mock_interior_solver
        )
        self.assertEqual(rec["solver_status"], "completed")
        self.assertEqual(rec["resolutions_used"], [100, 200, 400])
        self.assertEqual(rec["regime"], "kerr_ring_singularity_approach")
        self.assertAlmostEqual(
            rec["convergence_tau_eff_interior_observed_order"], 1.0
        )
        self.assertAlmostEqual(
            rec["convergence_tau_eff_interior_richardson_extrapolated_value"],
            2.0,
        )
        self.assertAlmostEqual(rec["convergence_rel_err_tau"], 0.01)
        self.assertEqual(
            rec["convergence_tau_eff_interior_convergence_status"],
            "converging_but_tolerance_not_reached",
        )
        self.assertEqual(rec["is_cauchy_regular_values"], [True, True, True])
        self.assertTrue(rec["is_cauchy_regular_stable"])
        for cle in (
            "omega_conf_min",
            "omega_conf_max",
            "q_conf_asymptotic",
            "tau_eff_interior",
            "ds_eff_dsigma_exponent",
        ):
            self.assertIn(
                "convergence_" + cle + "_convergence_status", rec
            )

    def test_regime_schwarzschild(self):
        cfg = InteriorDomainConfig(base_resolution=100)
        rec = evaluate_interior_point(
            cfg, 0.0, math.pi / 2.0, _mock_interior_solver
        )
        self.assertEqual(
            rec["regime"], "schwarzschild_central_singularity_approach"
        )
        self.assertIsNone(rec["r_minus"])
        self.assertAlmostEqual(rec["r_plus"], 2.0)

    def test_regime_hors_equateur(self):
        cfg = InteriorDomainConfig(base_resolution=100)
        rec = evaluate_interior_point(
            cfg, 0.5, math.pi / 3.0, _mock_interior_solver
        )
        self.assertEqual(rec["regime"], "kerr_off_equatorial_disk_approach")

    def test_intervalle_invalide_ne_lance_pas_le_solveur(self):
        cfg = InteriorDomainConfig(
            base_resolution=100, inner_horizon_offset=1.0
        )
        compteur = _CompteurAppels(_mock_interior_solver)
        rec = evaluate_interior_point(
            cfg, 0.5, math.pi / 2.0, compteur
        )
        self.assertEqual(compteur.appels, [])
        self.assertEqual(
            rec["solver_status"], "not_run_invalid_radial_interval"
        )
        self.assertEqual(rec["convergence_status"], "not_run")
        self.assertEqual(rec["resolutions_used"], [])

    def test_solveur_recoit_domaine_attendu(self):
        cfg = InteriorDomainConfig(base_resolution=100)
        compteur = _CompteurAppels(_mock_interior_solver)
        evaluate_interior_point(cfg, 0.5, math.pi / 2.0, compteur)
        self.assertEqual(len(compteur.appels), 3)
        self.assertEqual(
            [appel[5] for appel in compteur.appels], [100, 200, 400]
        )
        for appel in compteur.appels:
            r_start = appel[3]
            r_end = appel[4]
            self.assertAlmostEqual(r_end, cfg.r_singularity_cutoff)
            self.assertLess(r_start, 0.14)
            self.assertGreater(r_start, r_end)

    def test_cauchy_instable_detecte(self):
        cfg = InteriorDomainConfig(base_resolution=100)
        rec = evaluate_interior_point(
            cfg, 0.5, math.pi / 2.0, _mock_interior_cauchy_instable
        )
        self.assertEqual(
            rec["is_cauchy_regular_values"], [True, False, False]
        )
        self.assertFalse(rec["is_cauchy_regular_stable"])

    def test_cle_manquante_leve_erreur(self):
        cfg = InteriorDomainConfig(base_resolution=100)
        with self.assertRaises(ValueError):
            evaluate_interior_point(
                cfg, 0.5, math.pi / 2.0, _mock_interior_missing_key
            )

# =====================================================================
# measure_spin_effect avec solveur factice
# =====================================================================

class TestSpinEvaluation(unittest.TestCase):
    def test_mock_chi_positif(self):
        cfg = SweepConfig(base_resolution=100)
        rec = evaluate_single_spin(cfg, 0.5, _mock_spin_solver)
        self.assertEqual(rec["solver_status"], "completed")
        self.assertEqual(rec["resolutions_used"], [100, 200, 400])
        self.assertEqual(rec["q_sign_changes_values"], [2, 2, 2])
        self.assertTrue(rec["q_sign_changes_stable"])
        self.assertAlmostEqual(
            rec["[STRIPPED 65 bytes]"],
            3.0,
        )
        self.assertAlmostEqual(rec["convergence_rel_err_tau"], 0.02 / 3.0)
        self.assertEqual(
            rec["convergence_tau_status"],
            "converging_but_tolerance_not_reached",
        )

    def test_mock_chi_zero_tau_non_applicable(self):
        cfg = SweepConfig(base_resolution=100)
        rec = evaluate_single_spin(cfg, 0.0, _mock_spin_solver)
        self.assertIsNone(rec["tau_eff_to_inner_margin"])
        self.assertEqual(
            rec["convergence_tau_status"],
            "not_applicable_no_schwarzschild_inner_horizon",
        )
        self.assertIsNone(rec["convergence_rel_err_tau"])

    def test_tau_omis_pour_chi_zero_accepte(self):
        cfg = SweepConfig(base_resolution=100)
        rec = evaluate_single_spin(
            cfg, 0.0, _mock_spin_sans_tau_si_chi_zero
        )
        self.assertIsNone(rec["tau_eff_to_inner_margin"])

    def test_solveur_spin_recoit_geometrie(self):
        cfg = SweepConfig(base_resolution=100)
        compteur = _CompteurAppels(_mock_spin_solver)
        evaluate_single_spin(cfg, 0.5, compteur)
        self.assertEqual(len(compteur.appels), 3)
        self.assertEqual(
            [appel[3] for appel in compteur.appels], [100, 200, 400]
        )
        for appel in compteur.appels:
            geom = appel[2]
            self.assertAlmostEqual(geom["chi"], 0.5)
            self.assertIsNotNone(geom["r_minus"])

    def test_sign_changes_instable_detecte(self):
        cfg = SweepConfig(base_resolution=100)
        rec = evaluate_single_spin(cfg, 0.5, _mock_spin_sign_instable)
        self.assertEqual(rec["q_sign_changes_values"], [0, 1, 1])
        self.assertFalse(rec["q_sign_changes_stable"])

    def test_sign_changes_invalide(self):
        cfg = SweepConfig(base_resolution=100)
        with self.assertRaises(TypeError):
            evaluate_single_spin(cfg, 0.5, _mock_spin_bad_sign)

# =====================================================================
# Deltas Schwarzschild et validation
# =====================================================================

class TestDeltasAndValidation(unittest.TestCase):
    def test_attach_deltas(self):
        base = {
            "chi": 0.0,
            "r_plus": 2.0,
            "kappa_plus": 0.25,
            "omega_plus": 0.0,
        }
        other = {
            "chi": 0.5,
            "r_plus": 1.8660254037844386,
            "kappa_plus": 0.2320508075688773,
            "omega_plus": 0.1339745962155614,
        }
        enriched = attach_schwarzschild_deltas([base, other])
        self.assertEqual(
            enriched[0]["schwarzschild_comparison_status"], "reference"
        )
        self.assertEqual(
            enriched[1]["schwarzschild_comparison_status"],
            "partial_common_geometry_only",
        )
        self.assertAlmostEqual(
            enriched[1]["delta_r_plus"], -0.1339745962155614
        )
        self.assertAlmostEqual(
            enriched[1]["rel_delta_r_plus"], -0.1339745962155614 / 2.0
        )
        self.assertEqual(
            enriched[1]["rel_delta_omega_plus"],
            "not_defined_zero_reference",
        )
        self.assertEqual(enriched[1]["delta_q_conf_min"], "not_applicable")
        self.assertEqual(
            enriched[1]["delta_tau_eff_to_inner_margin"], "not_applicable"
        )

    def test_delta_non_calcule_si_non_fini(self):
        base = {
            "chi": 0.0,
            "r_plus": float("inf"),
            "kappa_plus": 0.25,
            "omega_plus": 0.0,
        }
        other = {
            "chi": 0.5,
            "r_plus": 1.86,
            "kappa_plus": 0.23,
            "omega_plus": 0.13,
        }
        enriched = attach_schwarzschild_deltas([base, other])
        self.assertEqual(enriched[1]["delta_r_plus"], "not_computed")
        self.assertEqual(enriched[1]["rel_delta_r_plus"], "not_computed")

    def test_attach_sans_reference(self):
        with self.assertRaises(ValueError):
            attach_schwarzschild_deltas([{"chi": 0.5}])

    def test_validate_interior_invalides(self):
        mauvais = [
            {"mass": 0.0},
            {"mass": float("nan")},
            {"field_mass": -1.0},
            {"base_resolution": 1},
            {"convergence_factor": 1},
            {"r_singularity_cutoff": 0.0},
            {"inner_horizon_offset": -1.0},
            {"chi_values": ()},
            {"theta_values": ()},
            {"chi_values": (1.0,)},
            {"chi_values": (0.0, 0.0)},
            {"theta_values": (0.0, 0.0)},
            {"theta_values": (-0.1,)},
            {"theta_values": (math.pi + 0.1,)},
        ]
        for kwargs in mauvais:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    validate_interior_config(
                        InteriorDomainConfig(**kwargs)
                    )

    def test_validate_spin_invalides(self):
        mauvais = [
            {"mass": 0.0},
            {"theta": -0.1},
            {"theta": math.pi + 0.1},
            {"field_mass": -1.0},
            {"base_resolution": 1},
            {"convergence_factor": 1},
            {"r_inner_margin": 0.0},
            {"r_outer_max": 0.0},
            {"chi_values": ()},
            {"chi_values": (1.0,)},
            {"chi_values": (0.0, 0.0)},
        ]
        for kwargs in mauvais:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    validate_spin_config(SweepConfig(**kwargs))

    def test_validate_configs_valides(self):
        validate_interior_config(InteriorDomainConfig())
        validate_spin_config(SweepConfig())

# =====================================================================
# Exports
# =====================================================================

class TestExports(unittest.TestCase):
    def test_export_interior(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = InteriorDomainConfig(
                base_resolution=100, output_dir=tmp
            )
            rec = evaluate_interior_point(
                cfg, 0.5, math.pi / 2.0, _mock_interior_solver
            )
            export_interior_report(cfg, [rec])
            csv_path = Path(tmp) / "ring_singularity_extension.csv"
            json_path = Path(tmp) / "ring_singularity_report.json"
            self.assertTrue(csv_path.exists())
            self.assertTrue(json_path.exists())
            report = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(report["metadata"]["record_count"], 1)
            self.assertIn("unverified_hypotheses", report)
            self.assertIn("methodological_notes", report)

    def test_export_interior_csv_relisible(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = InteriorDomainConfig(
                base_resolution=100, output_dir=tmp
            )
            rec = evaluate_interior_point(
                cfg, 0.5, math.pi / 2.0, _mock_interior_solver
            )
            export_interior_report(cfg, [rec])
            csv_path = Path(tmp) / "ring_singularity_extension.csv"
            with csv_path.open(newline="", encoding="utf-8") as f:
                lignes = list(csv.DictReader(f))
            self.assertEqual(len(lignes), 1)
            self.assertIn("chi", lignes[0])
            self.assertIn("convergence_status", lignes[0])

    def test_export_interior_valeur_infinie_ne_plante_pas(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = InteriorDomainConfig(
                base_resolution=100, output_dir=tmp
            )
            export_interior_report(
                cfg, [{"chi": 0.5, "valeur": float("inf")}]
            )
            json_path = Path(tmp) / "ring_singularity_report.json"
            report = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertIsNone(report["results"][0]["valeur"])

    def test_export_interior_sans_enregistrement(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = InteriorDomainConfig(
                base_resolution=100, output_dir=tmp
            )
            export_interior_report(cfg, [])
            self.assertFalse(
                (Path(tmp) / "ring_singularity_extension.csv").exists()
            )
            json_path = Path(tmp) / "ring_singularity_report.json"
            self.assertTrue(json_path.exists())
            report = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(report["metadata"]["record_count"], 0)

    def test_export_spin(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = SweepConfig(base_resolution=100, output_dir=tmp)
            rec0 = evaluate_single_spin(cfg, 0.0, _mock_spin_solver)
            rec05 = evaluate_single_spin(cfg, 0.5, _mock_spin_solver)
            enriched = attach_schwarzschild_deltas([rec0, rec05])
            export_results(cfg, enriched)
            csv_path = Path(tmp) / "spin_effect_comparison.csv"
            json_path = Path(tmp) / "spin_effect_report.json"
            self.assertTrue(csv_path.exists())
            self.assertTrue(json_path.exists())
            report = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(report["metadata"]["record_count"], 2)
            self.assertEqual(
                report["comparison_contract"]["reference"],
                "Schwarzschild, chi=0",
            )

    def test_export_spin_sans_enregistrement(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = SweepConfig(base_resolution=100, output_dir=tmp)
            export_results(cfg, [])
            self.assertFalse(
                (Path(tmp) / "spin_effect_comparison.csv").exists()
            )
            self.assertTrue(
                (Path(tmp) / "spin_effect_report.json").exists()
            )

# =====================================================================
# Bout en bout avec main et solveur factice
# =====================================================================

class TestMainBoutEnBout(unittest.TestCase):
    def test_main_ring_avec_mock(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = InteriorDomainConfig(
                base_resolution=100,
                chi_values=(0.0, 0.5),
                theta_values=(math.pi / 2.0,),
                output_dir=tmp,
            )
            records = main_ring(cfg, solver_fn=_mock_interior_solver)
            self.assertEqual(len(records), 2)
            self.assertTrue(
                (Path(tmp) / "ring_singularity_report.json").exists()
            )
            self.assertTrue(
                (Path(tmp) / "ring_singularity_extension.csv").exists()
            )

    def test_main_spin_avec_mock(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = SweepConfig(
                base_resolution=100,
                chi_values=(0.0, 0.5),
                output_dir=tmp,
            )
            records = main_spin(cfg, solver_fn=_mock_spin_solver)
            self.assertEqual(len(records), 2)
            self.assertTrue(
                (Path(tmp) / "spin_effect_report.json").exists()
            )
            self.assertTrue(
                (Path(tmp) / "spin_effect_comparison.csv").exists()
            )

if __name__ == "__main__":
    unittest.main(verbosity=2)
