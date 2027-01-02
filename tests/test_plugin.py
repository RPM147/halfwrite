from __future__ import annotations

import pytest

pytest_plugins = ["pytester"]


def test_fixture_in_pytest(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        """
        import inspect
        import pytest
        from halfwrite import InconclusiveError, InvalidCheckError, check_crash_safety

        def setup(root):
            (root / "f").write_bytes(b"old")

        def run(root):
            (root / "f").write_bytes(b"new")

        def test_fixture(crash_safety, tmp_path):
            signature = inspect.signature(check_crash_safety)
            expected = signature.replace(parameters=list(signature.parameters.values())[:-1])
            assert inspect.signature(crash_safety) == expected
            report = crash_safety(run, lambda root: root.is_relative_to(tmp_path),
                                  setup=setup, models=("kill",), max_states=3)
            assert report.states == 3
            assert not list(tmp_path.iterdir())

        def test_recover(crash_safety):
            def repair(root):
                if (root / "ready").exists():
                    pytest.fail("cannot replay twice")
                (root / "ready").touch()

            crash_safety(run, lambda root: (root / "ready").exists(), setup=setup,
                         recover=repair, models=("kill",))

        def test_links(crash_safety):
            def publish(root):
                (root / "alias").hardlink_to(root / "f")
                (root / "f").unlink()

            def check(root):
                if (root / "alias").exists() and (root / "f").exists():
                    assert (root / "alias").samefile(root / "f")
                assert any(p.read_bytes() == b"old" for p in root.iterdir())

            assert crash_safety(publish, check, setup=setup).states == 3

        def test_skip(crash_safety, tmp_path):
            def check(root):
                if not (root / "f").read_bytes():
                    pytest.skip("skip this check")
            try:
                crash_safety(run, check, setup=setup)
            finally:
                assert not list(tmp_path.iterdir())

        def test_invalid(crash_safety):
            with pytest.raises(InvalidCheckError, match="baseline"):
                crash_safety(run, lambda root: pytest.fail("baseline"), setup=setup)

        def test_async(crash_safety):
            async def check(root):
                return False
            with pytest.raises(InconclusiveError, match="check.*asyncio.run"):
                crash_safety(run, check, setup=setup)

        def test_failure(crash_safety):
            def check(root):
                if not (root / "f").read_bytes():
                    pytest.fail("unexpected empty file")
            crash_safety(run, check, setup=setup)

        def test_done(crash_safety):
            def done(root):
                if (root / "f").read_bytes() != b"new":
                    pytest.fail("not durable")
            crash_safety(run, lambda root: True, setup=setup, check_done=done)
        """
    )
    result = pytester.runpytest_subprocess("-q", "--tb=long")
    result.assert_outcomes(passed=4, skipped=1, failed=3)
    output = result.stdout.str()
    assert "unexpected empty file" in output and "not durable" in output
    assert "process kill after step" in output and "power loss after step" in output
    assert "during recovery breaks recover" in output and "cannot replay twice" in output
    assert "_runner.py" not in output and "_plugin.py:" not in output
