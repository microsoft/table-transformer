# How to Import table-transformer As a Package
This file provides exact instructions on how to use table-transformer as a package.

## Directory Setup
1. Create a directory `parent_directory` (e.g., `table_transformer_parent`)
2. Clone the repository inside this directory, such that the structure is:

```
table_transformer_parent/table_transformer/
```

3. Create `parent_directory/pyproject.toml`.

### `pyproject.toml`

```toml
[build-system]
requires = ["setuptools>=61.0"]
build-backend = "setuptools.build_meta"

[project]
name = "table_transformer"
version = "0.1.0"
description = "Local version of table-transformer"
authors = [
 { name="Your Name", email="you@example.com" }
]
dependencies = []

[tool.setuptools.packages.find]
where = ["."]
````

## How to Install

Activate your `tables-detr` conda environment, then run:

```bash
pip install path/to/parent_directory
```

## Example Use

```python
from table_transformer.src.inference import TableExtractionPipeline

# Example paths and devices (adjust to your setup)
pipeline = TableExtractionPipeline(
        det_device=DEVICES["det"],
        str_device=DEVICES["str"],
        det_config_path=paths["det_config"],
        det_model_path=paths["det_model"],
        str_config_path=paths["str_config"],
        str_model_path=paths["str_model"],
    )

pix = page.get_pixmap(dpi=200)
image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)

# Run detection
detect = pipeline.detect(image, [])
```