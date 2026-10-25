import churn


def test_package_exposes_version():
    assert isinstance(churn.__version__, str)
    assert churn.__version__.count(".") == 2
