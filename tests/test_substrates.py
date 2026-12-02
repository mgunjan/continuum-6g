"""Unit tests for continuum6g.substrates."""

import unittest

from continuum6g.substrates import (
    DigitalTwinAdapter,
    ExperimentManifest,
    HilOtaAdapter,
    ProtocolSimAdapter,
    SubstrateAdapter,
    SubstrateRegistry,
    SubstrateResult,
)


class TestDataclassesAndBase(unittest.TestCase):
    def test_experiment_manifest_defaults(self) -> None:
        manifest = ExperimentManifest(experiment_id="exp-001", scenario="o1_if_match_cas")
        self.assertEqual(manifest.seed, 42)
        self.assertEqual(manifest.parameters, {})
        self.assertEqual(manifest.kpi_thresholds, {})

    def test_substrate_result_fields(self) -> None:
        result = SubstrateResult(
            substrate_name="protocol_sim",
            stage="simulation",
            experiment_id="exp-001",
            passed=True,
            metrics={"q1_applied": True},
            events=[{"step": 1}],
            failure_reason=None,
            raw_log="ok",
        )
        self.assertTrue(result.passed)
        self.assertEqual(result.metrics["q1_applied"], True)
        self.assertIsNone(result.failure_reason)

    def test_substrate_adapter_is_abstract(self) -> None:
        with self.assertRaises(TypeError):
            SubstrateAdapter()  # type: ignore[abstract]


class TestProtocolSimAdapter(unittest.TestCase):
    def setUp(self) -> None:
        self.adapter = ProtocolSimAdapter()

    def test_identity(self) -> None:
        self.assertEqual(self.adapter.name, "protocol_sim")
        self.assertEqual(self.adapter.stage, "simulation")

    def test_o1_if_match_cas_passes(self) -> None:
        manifest = ExperimentManifest(
            experiment_id="exp-cas-pass",
            scenario="o1_if_match_cas",
            parameters={"tilt_deg": 7.5},
            kpi_thresholds={},
        )
        result = self.adapter.run(manifest)
        self.assertTrue(result.passed)
        self.assertIsNone(result.failure_reason)
        self.assertTrue(result.metrics["q1_applied"])
        self.assertTrue(result.metrics["q2_survived"])
        self.assertTrue(result.metrics["stale_rejected"])
        self.assertEqual(result.metrics["error_code"], "txid-mismatch")
        self.assertEqual(result.metrics["final_tilt_deg"], 7.5)
        self.assertIn("txid-mismatch", result.raw_log)
        self.assertEqual(len(result.events), 2)
        self.assertEqual(result.events[1]["error"], "txid-mismatch")

    def test_o1_if_match_cas_fails_when_cas_disabled(self) -> None:
        manifest = ExperimentManifest(
            experiment_id="exp-cas-fail",
            scenario="o1_if_match_cas",
            parameters={"cas_enabled": False},
            kpi_thresholds={},
        )
        result = self.adapter.run(manifest)
        self.assertFalse(result.passed)
        self.assertTrue(result.metrics["q1_applied"])
        self.assertFalse(result.metrics["q2_survived"])
        self.assertIsNotNone(result.failure_reason)

    def test_e3_prb_mask_monotonic_passes(self) -> None:
        manifest = ExperimentManifest(
            experiment_id="exp-e3-mask",
            scenario="e3_prb_mask_monotonic",
            parameters={},
            kpi_thresholds={},
        )
        result = self.adapter.run(manifest)
        self.assertTrue(result.passed)
        self.assertIsNone(result.failure_reason)
        self.assertEqual(result.metrics["active_prb_mask"], "0x00FF")
        self.assertEqual(result.metrics["narrowing_attempt_mask"], "0x000F")
        self.assertTrue(result.metrics["narrowing_rejected"])
        self.assertEqual(result.metrics["narrowing_error"], "lease-priority-conflict")
        self.assertEqual(result.metrics["widening_attempt_mask"], "0x0FFF")
        self.assertTrue(result.metrics["widening_accepted"])
        self.assertEqual(result.metrics["effective_prb_mask"], "0x0FFF")
        self.assertTrue(result.metrics["monotonic_preserved"])
        self.assertIn("lease-priority-conflict", result.raw_log)

    def test_e3_prb_mask_monotonic_detects_priority_violation(self) -> None:
        manifest = ExperimentManifest(
            experiment_id="exp-e3-mask-fail",
            scenario="e3_prb_mask_monotonic",
            parameters={"e3_lease_priority": 10, "o1_writer_priority": 50},
            kpi_thresholds={},
        )
        result = self.adapter.run(manifest)
        self.assertFalse(result.passed)
        self.assertFalse(result.metrics["narrowing_rejected"])
        self.assertIsNotNone(result.failure_reason)

    def test_generic_protocol_check_pass_and_fail(self) -> None:
        pass_manifest = ExperimentManifest(
            experiment_id="exp-generic-pass",
            scenario="yang_schema_lint",
            parameters={"checks": {"leaf_types": True, "xpath_valid": True}, "latency_ms": 4.2},
            kpi_thresholds={"max_latency_ms": 10.0},
        )
        pass_res = self.adapter.run(pass_manifest)
        self.assertTrue(pass_res.passed)
        self.assertIsNone(pass_res.failure_reason)

        fail_manifest = ExperimentManifest(
            experiment_id="exp-generic-fail",
            scenario="yang_schema_lint",
            parameters={"inject_fault": True, "checks": {"leaf_types": False}},
            kpi_thresholds={},
        )
        fail_res = self.adapter.run(fail_manifest)
        self.assertFalse(fail_res.passed)
        self.assertIsNotNone(fail_res.failure_reason)


class TestDigitalTwinAdapter(unittest.TestCase):
    def setUp(self) -> None:
        self.twin = DigitalTwinAdapter()

    def test_identity(self) -> None:
        self.assertEqual(self.twin.name, "digital_twin")
        self.assertEqual(self.twin.stage, "digital_twin")
        self.assertEqual(self.twin.rsrp_offset_db, 0.0)
        self.assertEqual(self.twin.sinr_offset_db, 0.0)

    def test_cho_anti_pingpong_sweep_3_to_200_kmh(self) -> None:
        manifest = ExperimentManifest(
            experiment_id="exp-cho-sweep",
            scenario="cho_anti_pingpong_sweep",
            parameters={},
            kpi_thresholds={"min_cho_success_rate": 1.0, "max_pingpong_rate": 0.05},
            seed=42,
        )
        result = self.twin.run(manifest)
        self.assertTrue(result.passed, msg=result.failure_reason)
        self.assertIsNone(result.failure_reason)

        metrics = result.metrics
        self.assertEqual(metrics["speeds_kmh"], [3, 30, 60, 120, 200])
        self.assertEqual(metrics["trials_per_speed"], 5)
        self.assertEqual(metrics["total_trials"], 25)
        self.assertEqual(metrics["cho_success_rate"], 1.0)
        self.assertLessEqual(metrics["pingpong_rate"], 0.05)
        self.assertGreater(metrics["baseline_pingpong_rate"], 0.2)
        self.assertLess(metrics["pingpong_rate"], metrics["baseline_pingpong_rate"])
        self.assertEqual(metrics["a3_offset_initial_db"], 5.0)
        self.assertEqual(metrics["a3_offset_adapted_db"], 10.0)
        self.assertLess(
            metrics["cho_handover_interruption_ms"],
            metrics["baseline_handover_interruption_ms"],
        )

        per_speed = metrics["per_speed"]
        for speed in [3, 30, 60, 120, 200]:
            entry = per_speed[str(speed)]
            self.assertEqual(entry["cho_success_count"], 5)
            self.assertEqual(entry["trials"], 5)
            self.assertLessEqual(entry["cho_pingpong_count"], entry["baseline_pingpong_count"])
            self.assertIn("mean_rsrp_dbm", entry)
            self.assertIn("mean_sinr_db", entry)
            self.assertIn("cho_handover_interruption_ms", entry)

    def test_cho_sweep_seed_determinism(self) -> None:
        m1 = ExperimentManifest(experiment_id="exp-det", scenario="cho_anti_pingpong_sweep", seed=123)
        m2 = ExperimentManifest(experiment_id="exp-det", scenario="cho_anti_pingpong_sweep", seed=123)
        m3 = ExperimentManifest(experiment_id="exp-det", scenario="cho_anti_pingpong_sweep", seed=999)

        r1 = self.twin.run(m1)
        r2 = self.twin.run(m2)
        r3 = self.twin.run(m3)

        self.assertEqual(r1.metrics, r2.metrics)
        self.assertEqual(r1.events, r2.events)
        self.assertEqual(r1.raw_log, r2.raw_log)
        self.assertNotEqual(r1.metrics["mean_rsrp_dbm"], r3.metrics["mean_rsrp_dbm"])

    def test_cho_sweep_threshold_failure(self) -> None:
        manifest = ExperimentManifest(
            experiment_id="exp-cho-strict",
            scenario="cho_anti_pingpong_sweep",
            kpi_thresholds={"min_cho_success_rate": 1.01},
        )
        result = self.twin.run(manifest)
        self.assertFalse(result.passed)
        self.assertIsNotNone(result.failure_reason)

    def test_o1_e3_prb_blanking(self) -> None:
        manifest = ExperimentManifest(
            experiment_id="exp-o1-e3",
            scenario="o1_e3_prb_blanking",
            parameters={
                "tilt_deg": 6.0,
                "tx_power_dbm": 43.0,
                "backhaul_stall_ms": 300.0,
                "o1_requested_prb_mask": "0x000F",
            },
            kpi_thresholds={"min_rsrp_dbm": -100.0, "min_sinr_db": 8.0},
            seed=42,
        )
        result = self.twin.run(manifest)
        self.assertTrue(result.passed, msg=result.failure_reason)
        self.assertTrue(result.metrics["q1_applied"])
        self.assertTrue(result.metrics["q2_survived"])
        self.assertTrue(result.metrics["q3_kpi_verified"])
        self.assertEqual(result.metrics["active_prb_mask"], "0x00FF")
        self.assertEqual(result.metrics["effective_prb_mask"], "0x00FF")
        self.assertIsInstance(result.metrics["mean_rsrp_dbm"], float)
        self.assertIsInstance(result.metrics["mean_sinr_db"], float)

        # Widening mask should expand effective_prb_mask monotonically.
        widening_manifest = ExperimentManifest(
            experiment_id="exp-o1-e3-widen",
            scenario="o1_e3_prb_blanking",
            parameters={"o1_requested_prb_mask": "0x0FFF"},
        )
        widened = self.twin.run(widening_manifest)
        self.assertTrue(widened.passed)
        self.assertEqual(widened.metrics["effective_prb_mask"], "0x0FFF")

    def test_o1_e3_prb_blanking_q3_failure(self) -> None:
        manifest = ExperimentManifest(
            experiment_id="exp-o1-e3-q3-fail",
            scenario="o1_e3_prb_blanking",
            kpi_thresholds={"min_sinr_db": 50.0},
        )
        result = self.twin.run(manifest)
        self.assertFalse(result.passed)
        self.assertFalse(result.metrics["q3_kpi_verified"])
        self.assertIsNotNone(result.failure_reason)

    def test_unsupported_scenario_returns_failure(self) -> None:
        manifest = ExperimentManifest(experiment_id="exp-unknown", scenario="nonexistent")
        result = self.twin.run(manifest)
        self.assertFalse(result.passed)
        self.assertIn("nonexistent", result.failure_reason or "")


class TestHilOtaAdapterAndCalibration(unittest.TestCase):
    def test_hil_dry_run(self) -> None:
        hil = HilOtaAdapter(dry_run=True)
        self.assertEqual(hil.name, "hil_ota")
        self.assertEqual(hil.stage, "hil_ota")

        manifest = ExperimentManifest(
            experiment_id="exp-hil-dry",
            scenario="cho_anti_pingpong_sweep",
        )
        result = hil.run(manifest)
        self.assertTrue(result.passed)
        self.assertEqual(result.metrics["mode"], "dry_run")
        self.assertEqual(result.metrics["readiness"], "ready")
        self.assertIsNone(result.failure_reason)

    def test_hil_live_without_rig_fails_cleanly(self) -> None:
        hil = HilOtaAdapter(dry_run=False)
        manifest = ExperimentManifest(experiment_id="exp-hil-live", scenario="o1_e3_prb_blanking")
        result = hil.run(manifest)
        self.assertFalse(result.passed)
        self.assertEqual(result.metrics["readiness"], "not_attached")
        self.assertIsNotNone(result.failure_reason)

    def test_hil_live_with_rig_and_field_metrics(self) -> None:
        hil = HilOtaAdapter(dry_run=False, rig_endpoint="usrp://192.168.10.2")
        manifest = ExperimentManifest(
            experiment_id="exp-hil-capture",
            scenario="o1_e3_prb_blanking",
            parameters={"field_metrics": {"mean_rsrp_dbm": -86.2, "mean_sinr_db": 14.1}},
            kpi_thresholds={"min_rsrp_dbm": -95.0, "min_sinr_db": 10.0},
        )
        result = hil.run(manifest)
        self.assertTrue(result.passed)
        self.assertTrue(result.metrics["rig_attached"])
        self.assertEqual(result.metrics["mean_sinr_db"], 14.1)

    def test_field_to_twin_calibration_loop(self) -> None:
        twin = DigitalTwinAdapter()
        hil = HilOtaAdapter(dry_run=True)
        manifest = ExperimentManifest(
            experiment_id="exp-cal",
            scenario="o1_e3_prb_blanking",
            seed=42,
        )

        before = twin.run(manifest)
        twin_rsrp = before.metrics["mean_rsrp_dbm"]
        twin_sinr = before.metrics["mean_sinr_db"]

        field_rsrp = twin_rsrp - 2.5
        field_sinr = twin_sinr + 1.75
        cal = hil.calibrate_twin_from_field(
            twin=twin,
            field_rsrp_dbm=field_rsrp,
            twin_rsrp_dbm=twin_rsrp,
            field_sinr_db=field_sinr,
            twin_sinr_db=twin_sinr,
        )
        self.assertAlmostEqual(cal["rsrp_delta_db"], -2.5, places=5)
        self.assertAlmostEqual(cal["sinr_delta_db"], 1.75, places=5)
        self.assertAlmostEqual(twin.rsrp_offset_db, -2.5, places=5)
        self.assertAlmostEqual(twin.sinr_offset_db, 1.75, places=5)

        after = twin.run(manifest)
        self.assertAlmostEqual(after.metrics["mean_rsrp_dbm"], field_rsrp, places=3)
        self.assertAlmostEqual(after.metrics["mean_sinr_db"], field_sinr, places=3)

        # Second round refinement accumulates cleanly to match updated field measurement.
        field_rsrp_2 = field_rsrp + 0.5
        field_sinr_2 = field_sinr - 0.25
        cal2 = hil.calibrate_twin_from_field(
            twin=twin,
            field_rsrp_dbm=field_rsrp_2,
            twin_rsrp_dbm=after.metrics["mean_rsrp_dbm"],
            field_sinr_db=field_sinr_2,
            twin_sinr_db=after.metrics["mean_sinr_db"],
        )
        self.assertAlmostEqual(cal2["rsrp_offset_db"], -2.0, places=3)
        self.assertAlmostEqual(cal2["sinr_offset_db"], 1.5, places=3)


class TestSubstrateRegistry(unittest.TestCase):
    def test_default_registry_contains_all_substrates(self) -> None:
        registry = SubstrateRegistry.default_registry()
        self.assertEqual(len(registry), 3)
        self.assertIn("protocol_sim", registry)
        self.assertIn("digital_twin", registry)
        self.assertIn("hil_ota", registry)

        names = [adapter.name for adapter in registry.list_adapters()]
        self.assertEqual(names, ["protocol_sim", "digital_twin", "hil_ota"])

        self.assertIsInstance(registry.get("protocol_sim"), ProtocolSimAdapter)
        self.assertIsInstance(registry.get("digital_twin"), DigitalTwinAdapter)
        self.assertIsInstance(registry.get("hil_ota"), HilOtaAdapter)

    def test_registry_register_and_missing_lookup(self) -> None:
        registry = SubstrateRegistry()
        self.assertEqual(len(registry), 0)
        with self.assertRaises(KeyError):
            registry.get("missing")

        custom_twin = DigitalTwinAdapter(rsrp_offset_db=-1.0, sinr_offset_db=0.5)
        registry.register(custom_twin)
        self.assertIs(registry.get("digital_twin"), custom_twin)
        self.assertEqual(len(registry), 1)


if __name__ == "__main__":
    unittest.main()
