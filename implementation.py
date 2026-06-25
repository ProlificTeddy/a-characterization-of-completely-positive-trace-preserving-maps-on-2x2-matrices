import numpy as np
import torch

def is_cptp(matrix):
    """
    Check if a given matrix represents a Completely-Positive Trace-Preserving (CPTP) map.
    This is done for 2x2 matrices.
    """
    # Ensure the matrix is 4x4 (since it acts on 2x2 density matrices)
    if matrix.shape != (4, 4):
        raise ValueError("Input matrix must be 4x4 to represent a CPTP map on 2x2 matrices.")
    
    # Reshape the matrix into a 4x4 tensor
    choi_matrix = torch.tensor(matrix, dtype=torch.complex64)
    
    # Check Hermiticity: M == M†
    if not torch.allclose(choi_matrix, choi_matrix.conj().T):
        return False
    
    # Check Positive Semi-Definiteness: All eigenvalues >= 0
    eigenvalues = torch.linalg.eigvalsh(choi_matrix)
    if not torch.all(eigenvalues >= 0):
        return False
    
    # Check Trace-Preserving Property: Partial trace over output space equals identity
    # Reshape the Choi matrix to 2x2x2x2 for partial trace computation
    choi_tensor = choi_matrix.view(2, 2, 2, 2)
    partial_trace = torch.einsum('ijji->ij', choi_tensor)  # Partial trace over output space
    identity = torch.eye(2, dtype=torch.complex64)
    if not torch.allclose(partial_trace, identity):
        return False
    
    return True

if __name__ == '__main__':
    # Example of a valid CPTP map: Identity map
    identity_map = np.eye(4, dtype=np.complex64)
    print("Identity map is CPTP:", is_cptp(identity_map))
    
    # Example of an invalid map (not trace-preserving)
    invalid_map = np.array([[1, 0, 0, 0],
                            [0, 0.5, 0, 0],
                            [0, 0, 0.5, 0],
                            [0, 0, 0, 0.5]], dtype=np.complex64)
    print("Invalid map is CPTP:", is_cptp(invalid_map))
    
    # Example of a random Hermitian matrix (not necessarily CPTP)
    random_hermitian = np.array([[1, 0, 0, 0],
                                  [0, 1, 0, 0],
                                  [0, 0, 1, 0],
                                  [0, 0, 0, -1]], dtype=np.complex64)
    print("Random Hermitian map is CPTP:", is_cptp(random_hermitian))