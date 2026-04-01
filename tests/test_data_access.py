from alumina_optimisation.data_access import list_excel_files


def test_list_excel_files_returns_list() -> None:
    result = list_excel_files()
    assert isinstance(result, list)
