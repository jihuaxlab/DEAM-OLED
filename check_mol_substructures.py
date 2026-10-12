from rdkit import Chem
from rdkit.Chem import AllChem, Draw
from rdkit.Chem.Draw import rdMolDraw2D
import numpy as np

n_bit = 3072
# n_bit = 4096

def visualize_ecfp_bit(smiles, bit_id, fp_size=n_bit, radius=2, save_path=None):
    """
    Visualize the substructure corresponding to a given ECFP fingerprint bit.
    """
    # 1. Build the RDKit molecule object
    mol = Chem.MolFromSmiles(smiles)
    if not mol:
        print("Invalid SMILES")
        return

    # Optionally add hydrogens (usually not needed for visualization)
    # mol = Chem.AddHs(mol)

    # 2. Generate the ECFP fingerprint and obtain the bitInfoMap
    # bitInfoMap is a dict: {bitId: [(atomId, radius), ...]}
    bit_info = {}
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=fp_size, bitInfo=bit_info)
    arr = np.zeros((fp_size,), dtype=np.float32)
    AllChem.DataStructs.ConvertToNumpyArray(fp, arr)
    print(f"Fingerprint r: {radius} bit: {fp_size}:", arr)

    # 3. Check whether the requested bit is present
    if bit_id not in bit_info:
        print(f"⚠️ Warning: bit {bit_id} is not activated in this molecule "
              f"(the corresponding substructure is absent).")
        return

    # 4. Collect all atom environments mapping to this bit
    # Note: one bit may be produced by several different atom environments
    #       due to hash collisions; highlight all of them.
    matches = bit_info[bit_id]

    # Collect atom and bond IDs to highlight
    atoms_to_highlight = set()
    bonds_to_highlight = set()

    for atom_id, rad in matches:
        # Retrieve all bond indices within radius `rad` around atom_id
        # (rad here is the ECFP radius, i.e. the number of expansion steps)
        env = Chem.FindAtomEnvironmentOfRadiusN(mol, rad, atom_id)

        # Add these bonds to the highlight set
        bonds_to_highlight.update(env)

        # Also add the central atom to the atom highlight set
        atoms_to_highlight.add(atom_id)

    # 5. Drawing setup
    # Create the drawing object
    drawer = rdMolDraw2D.MolDraw2DCairo(400, 300)

    # Prepare highlight colours
    # Atom colours:
    atom_colors = {atom: (1.0, 0.5, 0.5) for atom in atoms_to_highlight}
    # Bond colours:
    bond_colors = {bond: (1.0, 0.0, 0.0) for bond in bonds_to_highlight}

    # Draw the molecule
    # Pass both highlightAtoms and highlightBonds
    drawer.DrawMolecule(
        mol,
        highlightAtoms=atoms_to_highlight,
        highlightBonds=bonds_to_highlight,
        highlightAtomColors=atom_colors,
        highlightBondColors=bond_colors
    )

    drawer.FinishDrawing()

    # 6. Show or save
    if save_path:
        with open(save_path, 'wb') as f:
            f.write(drawer.GetDrawingText())
        print(f"✅ Image saved to: {save_path}")

# ==========================================
# Usage example
# ==========================================

# SMILES
# 20260911
# dopant
smiles = "N#CC1=C(C(N2C3=C(C4=C2C=CC(C(C)(C)C)=C4)C=C(C(C)(C)C)C=C3)=CC(N5C6=C(C7=C5C=CC(C(C)(C)C)=C7)C=C(C(C)(C)C)C=C6)=C1N8C9=C(C%10=C8C=CC(C(C)(C)C)=C%10)C=C(C(C)(C)C)C=C9)N%11C%12=C(C%13=C%11C=CC(C(C)(C)C)=C%13)C=C(C(C)(C)C)C=C%12"

target_bit = 4160
target_name = "4tCzBN"

smiles = "c1(N2c3c(B4c5ccccc5N(c6c4c2ccc6)c7ccccc7)cccc3)ccccc1"

# host
# smiles = "O=P(c1ccccc1)(c2ccccc2)c(c3)ccc4c3c(cc(P(c5ccccc5)(c6ccccc6)=O)cc7)c7o4"
# target_bit = 2261

# smiles = "O=P(c1ccccc1)(c2ccccc2)c(c3)ccc4c3c(cc(P(c5ccccc5)(c6ccccc6)=O)cc7)c7o4"  # PPF
# target_name = "PPF"
# smiles = 'c1ccc([Si](c2ccccc2)(c2ccccc2)c2cccc(-c3nc(-n4c5ccccc5c5ccccc54)nc(-n4c5ccccc5c5ccccc54)n3)c2)cc1' # SiTRZCZ2
# target_name = "SiTRZCZ2"
# target_bit = 221
# target_bit = 3858


# Host (first 2048 bits)  Dopant (last 2048 bits)

if target_bit >= n_bit:
    target_bit = target_bit - n_bit

# Call the function
visualize_ecfp_bit(smiles, target_bit, save_path=f"./output/ecfp-structures/{target_name}-{n_bit}-{target_bit}.png")
