import importlib

import pytest
from helpers import running_on_ci

# Skip all tests if rdkit not installed
pytestmark = pytest.mark.skipif(
    (importlib.util.find_spec("rdkit") is None) & ~running_on_ci(),
    reason="rdkit tests only required for CI",
)


@pytest.mark.chemistry
def test_molecular_descriptors(chemdf):
    """Test conversion of Mol objects to 39 column molecular descriptors."""
    mol_desc = chemdf.smiles2mol("smiles", "mol").molecular_descriptors("mol")
    assert mol_desc.shape == (10, 39)

@pytest.mark.chemistry
def test_molecular_descriptors_column_names(chemdf):
    """Descriptor columns keep their RDKit names (no strip mangling)."""
    mol_desc = chemdf.smiles2mol("smiles", "mol").molecular_descriptors("mol")
    assert "Chi0n" in mol_desc.columns
    assert "Chi4v" in mol_desc.columns
    assert "HallKierAlpha" in mol_desc.columns
    assert "hi0n" not in mol_desc.columns
    assert "HallKierAlph" not in mol_desc.columns
