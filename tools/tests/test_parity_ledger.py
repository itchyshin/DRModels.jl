"""Regression tests for cross-language export name matching."""

import importlib.util
from pathlib import Path
import subprocess
import tempfile
import unittest


SCRIPT = Path(__file__).parents[1] / "parity_ledger.py"
SPEC = importlib.util.spec_from_file_location("parity_ledger", SCRIPT)
LEDGER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(LEDGER)


class StagedEmmeansTests(unittest.TestCase):
    pin = "99bb72f653ab9517475752b94b8da2b4022c4bb3"
    namespace = """
        S3method(emmeans::recover_data, drm_pair_association)
        S3method(emmeans::emm_basis,drm_pair_association)
        S3method(predict,drm_pair_association)
        export(association)
    """

    def test_pinned_refusals_are_separate_from_export_gaps(self):
        rows = LEDGER.staged_emmeans_rows(self.namespace, self.pin)
        self.assertEqual(set(rows), {"recover_data", "emm_basis"})
        for name, status in rows.items():
            self.assertIn("refuses", status)
            self.assertIn("#2120", status)
            self.assertNotIn(name, LEDGER.DELIBERATELY_NOT_PORTED)
            self.assertNotIn(name, LEDGER.NOT_CAPABILITY)

    def test_only_the_registered_generic_and_class_count(self):
        ns = """
            # S3method(emmeans::recover_data,drm_pair_association)
            S3method(emmeans::recover_data,drmTMB)
            S3method(other::recover_data,drm_pair_association)
            S3method(emmeans::emm_basis, drm_pair_association_extra)
            export(recover_data)
        """
        self.assertEqual(LEDGER.staged_emmeans_rows(ns, "old"), {})
        with self.assertRaisesRegex(ValueError, "recover_data"):
            LEDGER.staged_emmeans_rows(self.namespace.replace("::recover_data", "::other"), self.pin)

    def test_other_revisions_do_not_inherit_measured_behaviour(self):
        ns = self.namespace.replace("::emm_basis", "::another")
        rows = LEDGER.staged_emmeans_rows(ns, "99bb72f65" + "0" * 31)
        self.assertEqual(set(rows), {"recover_data"})
        self.assertIn("unverified", rows["recover_data"])
        self.assertNotIn("refuses", rows["recover_data"])


class ExportAliasTests(unittest.TestCase):
    def test_beta_family_matches_julia_beta_family_constructor(self):
        self.assertTrue(LEDGER.has_julia_twin("beta_family", ["Beta"]))

    def test_julia_exports_are_read_from_the_requested_git_ref(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            (repo / "src").mkdir()
            source = repo / "src" / "DRModels.jl"
            source.write_text("module DRModels\nexport CommittedName\n\nend\n")
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.email", "test@example.com"], check=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.name", "Test"], check=True)
            subprocess.run(["git", "-C", str(repo), "add", "src/DRModels.jl"], check=True)
            subprocess.run(["git", "-C", str(repo), "commit", "-qm", "fixture"], check=True)
            source.write_text("module DRModels\nexport DirtyWorkingTreeName\n\nend\n")

            self.assertEqual(LEDGER.drmjl_exports(repo, "HEAD"), ["CommittedName"])

    def test_exports_in_the_included_families_file_are_read(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            (repo / "src").mkdir()
            (repo / "src" / "DRModels.jl").write_text(
                'module DRModels\ninclude("distribution_families.jl")\nexport Named\n\nend\n')
            (repo / "src" / "distribution_families.jl").write_text("export Poisson, Gamma\n")
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            subprocess.run(["git", "-C", str(repo), "add", "src"], check=True)
            subprocess.run(["git", "-C", str(repo), "-c", "user.email=test@example.com",
                            "-c", "user.name=Test", "commit", "-qm", "fixture"], check=True)

            self.assertEqual(LEDGER.drmjl_exports(repo, "HEAD"), ["Gamma", "Named", "Poisson"])


if __name__ == "__main__":
    unittest.main()
