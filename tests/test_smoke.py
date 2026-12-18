import pytest

import gradlint


def test_package_version_available() -> None:
    assert gradlint.__version__


def test_core_version_matches_package() -> None:
    assert gradlint.core_version() == gradlint.__version__


@pytest.mark.parametrize("flag", ["-v", "--version"])
def test_version_banner(flag: str, capsys: pytest.CaptureFixture[str]) -> None:
    from gradlint import _gradlint, cli

    feature = "on" if "libdeflate" in _gradlint.build_features() else "off"
    with pytest.raises(SystemExit) as exit_info:
        cli.main([flag])
    assert exit_info.value.code == 0
    assert capsys.readouterr().out.splitlines() == [
        "=" * 60,
        "GradLint",
        f"Version: {gradlint.__version__} (core {gradlint.core_version()}, "
        f"libdeflate: {feature})",
        "Author: Marco Tagliaferri, PhD",
        "Center for Mind/Brain Sciences (CIMeC), University of Trento, Italy",
        "https://github.com/marcotag93/GradLint",
        "<marco.tagliaferri@unitn.it>  <marco.tagliaferri93@gmail.com>",
        "=" * 60,
    ]
