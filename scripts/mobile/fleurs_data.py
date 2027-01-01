"""Japanese FLEURS (google/fleurs ja_jp) split sizes and TSV columns."""

SIZES = {"train": 2292, "dev": 266, "test": 650}
FILE_COLUMN, TEXT_COLUMN, SAMPLES_COLUMN = 1, 3, 5


def tsv_fields(lines):
    """Split TSV lines into columns. Callers choose how to split the file into lines."""
    return [line.split("\t") for line in lines]
