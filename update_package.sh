# 1. Update package version in setup.py

# 2. Build package
python -m build

# 3. Upload to pip (pip install twine)
twine upload dist/*
