import torch
import torch.nn.functional as F
import itertools
import time
import numpy as np

def generate_noise_J(n, scale=1.0):
    J = torch.rand(n, n) * scale
    return (J + J.T) / 2 

def generate_low_rank1_J(n, rank, scale=1.0):
    U = torch.rand(n, rank) * (scale ** 0.5)
    return U @ U.T

def generate_low_rank_J(n, rank, scale=1.0):
    V = torch.rand((n, rank)) + 0.01
    A = V @ V.T
    A = (A / A.max()) * scale
    return A

def generate_sparse_J(n, sparsity=0.9, scale=1.0):
    J = torch.rand(n, n) * scale
    J = (J + J.T) / 2.0
    
    mask_raw = (torch.rand(n, n) > sparsity).float()
    mask_upper = torch.triu(mask_raw, diagonal=1)
    mask_sym = mask_upper + mask_upper.T         
    
    return J * mask_sym

def generate_mixed_J(n, rank, sparsity=0.95, scale=1.0):
    return generate_low_rank_J(n, rank, scale*0.5) + generate_sparse_J(n, sparsity, scale*0.5)

def generate_kronecker_J(n1, n2, scale=1.0):
    A = torch.rand(n1, n1) * (scale ** 0.5)
    B = torch.rand(n2, n2) * (scale ** 0.5)
    J = torch.kron(A + A.T, B + B.T) / 4.0
    return J 

def generate_toeplitz_J(n, scale=1.0):
    c = torch.rand(n) * scale
    row_idx = torch.arange(n).view(-1, 1)
    col_idx = torch.arange(n).view(1, -1)
    J = c[torch.abs(row_idx - col_idx)]
    return J

def generate_hankel_J(n, scale=1.0):
    sequence = torch.rand(2 * n - 1,) * scale
    row_indices = torch.arange(n).unsqueeze(1)
    col_indices = torch.arange(n)
    indices = row_indices + col_indices
    return sequence[indices]

def generate_circulant_J(n, scale= 1.0):
    num_unique = (n // 2) + 1
    unique_vals = torch.rand(num_unique) * scale
    c = torch.zeros(n, dtype=unique_vals.dtype)
    c[:num_unique] = unique_vals
    
    for i in range(1, (n + 1) // 2):
        c[n - i] = c[i]
        
    row_indices = torch.arange(n).unsqueeze(1)
    col_indices = torch.arange(n)
    indices = (col_indices - row_indices) % n
    return c[indices]

def generate_dist_r_J(n, r):
    idx = torch.arange(n, dtype=torch.float32)
    diff = torch.abs(idx.unsqueeze(0) - idx.unsqueeze(1))
    matrix = r ** diff
    return matrix



def get_batches(iterable, batch_size):
    iterator = iter(iterable)
    while chunk := list(itertools.islice(iterator, batch_size)):
        yield chunk

def get_batched_symmetric_mask(flat_masks, size):
    if size == 0:
        return torch.empty(flat_masks.shape[0], 0, 0, device=flat_masks.device)
    M = torch.zeros(flat_masks.shape[0], size, size, device=flat_masks.device)
    if size > 1:
        idx = torch.triu_indices(size, size, offset=1)
        M[:, idx[0], idx[1]] = flat_masks
        M = M + M.transpose(1, 2)
    return M


def batched_equivalent_laplacian(A, B, C, eps=1e-6):
    batch_size, n, m = C.shape
    if m == 0: return A
    D_B = torch.diag_embed(B.sum(dim=2))
    D_C_col = torch.diag_embed(C.sum(dim=1))
    I = torch.eye(m, device=B.device).unsqueeze(0).expand(batch_size, -1, -1)
    M = D_B + D_C_col - B + eps * I
    return A + torch.bmm(torch.bmm(C, torch.linalg.inv(M)), C.transpose(1, 2))


def evaluate_batch(J_target, pop_masks, n, m, steps=400, lr=0.15):
    pop_size = pop_masks.shape[0]
    device = J_target.device
    
    num_A_edges = n * (n - 1) // 2
    num_B_edges = m * (m - 1) // 2 if m > 1 else 0
    num_C_edges = n * m
    
    mask_A = get_batched_symmetric_mask(pop_masks[:, :num_A_edges], n)
    if m > 0:
        mask_B = get_batched_symmetric_mask(pop_masks[:, num_A_edges:num_A_edges+num_B_edges], m) if m > 1 else torch.zeros(pop_size, m, m, device=device)
        mask_C = pop_masks[:, -num_C_edges:].view(pop_size, n, m)
    else:
        mask_B = torch.zeros(pop_size, 0, 0, device=device)
        mask_C = torch.zeros(pop_size, n, 0, device=device)
    
    raw_A = torch.nn.Parameter(torch.randn(pop_size, n, n, device=device))
    raw_B = torch.nn.Parameter(torch.randn(pop_size, m, m, device=device)) if m > 0 else None
    raw_C = torch.nn.Parameter(torch.randn(pop_size, n, m, device=device)) if m > 0 else None
    
    params = [p for p in [raw_A, raw_B, raw_C] if p is not None]
    optimizer = torch.optim.Adam(params, lr=lr)
    
    offdiag_mask = ~torch.eye(n, dtype=torch.bool, device=device)
    J_target_offdiag = J_target[offdiag_mask]
    
    stage1_steps = min(50, steps)
    for _ in range(stage1_steps):
        optimizer.zero_grad()
        
        val_A = 0.5 * (F.softplus(raw_A) + F.softplus(raw_A).transpose(1, 2))
        A = val_A * mask_A
        
        if m > 0:
            val_B = 0.5 * (F.softplus(raw_B) + F.softplus(raw_B).transpose(1, 2)) if raw_B is not None else None
            val_C = F.softplus(raw_C)
            B = val_B * mask_B if m > 1 else torch.zeros(pop_size, m, m, device=device)
            C = val_C * mask_C
        else:
            B = torch.zeros(pop_size, 0, 0, device=device)
            C = torch.zeros(pop_size, n, 0, device=device)
            
        Y = batched_equivalent_laplacian(A, B, C)
        mse_per_item = ((Y[:, offdiag_mask] - J_target_offdiag)**2).mean(dim=1)
        
        loss = mse_per_item.sum()
        loss.backward()
        optimizer.step()
        
    if steps <= stage1_steps:
        return mse_per_item.detach()

    k_best = max(10, int(pop_size * 0.1)) 
    
    if k_best < pop_size:
        _, best_indices = torch.topk(mse_per_item, k=k_best, largest=False)
        
        mask_A = mask_A[best_indices]
        raw_A = torch.nn.Parameter(raw_A[best_indices].detach())
        params_new = [raw_A]
        
        if m > 0:
            mask_C = mask_C[best_indices]
            raw_C = torch.nn.Parameter(raw_C[best_indices].detach())
            params_new.append(raw_C)
            if m > 1:
                mask_B = mask_B[best_indices]
                raw_B = torch.nn.Parameter(raw_B[best_indices].detach())
                params_new.append(raw_B)
                
        optimizer = torch.optim.Adam(params_new, lr=lr)
        survivor_size = k_best
    else:
        best_indices = torch.arange(pop_size, device=device)
        survivor_size = pop_size

    for _ in range(steps - stage1_steps):
        optimizer.zero_grad()
        
        val_A = 0.5 * (F.softplus(raw_A) + F.softplus(raw_A).transpose(1, 2))
        A = val_A * mask_A
        
        if m > 0:
            val_B = 0.5 * (F.softplus(raw_B) + F.softplus(raw_B).transpose(1, 2)) if m > 1 else None
            val_C = F.softplus(raw_C)
            B = val_B * mask_B if m > 1 else torch.zeros(survivor_size, m, m, device=device)
            C = val_C * mask_C
        else:
            B = torch.zeros(survivor_size, 0, 0, device=device)
            C = torch.zeros(survivor_size, n, 0, device=device)
            
        Y = batched_equivalent_laplacian(A, B, C)
        mse_per_item = ((Y[:, offdiag_mask] - J_target_offdiag)**2).mean(dim=1)
        
        loss = mse_per_item.sum()
        loss.backward()
        optimizer.step()

    final_mse = torch.full((pop_size,), float('inf'), device=device)
    final_mse[best_indices] = mse_per_item.detach()
    
    return final_mse


def progressive_brute_force(J_target, n, m, max_edges_to_search=12, batch_size=5000):
    num_A_edges = n * (n - 1) // 2
    num_B_edges = m * (m - 1) // 2 if m > 1 else 0
    num_C_edges = n * m
    total_edges = num_A_edges + num_B_edges + num_C_edges
    
    TOLERANCE = 1e-11
    start_time = time.time()
    
    for k in range(0, max_edges_to_search + 1):
        combinations = itertools.combinations(range(total_edges), k)
        
        best_mask_for_k = None
        best_mse_for_k = float('inf')
        valid_masks_checked = 0 
        for chunk in get_batches(combinations, batch_size):
            pop_masks = torch.zeros(len(chunk), total_edges, dtype=torch.float32, device=J_target.device)
            indices_tensor = torch.tensor(chunk, dtype=torch.int64, device=pop_masks.device)
         
            pop_masks.scatter_(1, indices_tensor, 1.0)
            if m > 1:
                mask_C = pop_masks[:, -num_C_edges:].view(-1, n, m)
                powers = 2 ** torch.arange(n, dtype=torch.float32, device=pop_masks.device)
                hash_C = (mask_C * powers.unsqueeze(1)).sum(dim=1)
                
                valid_indices = torch.ones(pop_masks.shape[0], dtype=torch.bool, device=pop_masks.device)
                for j in range(m - 1):
                    valid_indices &= (hash_C[:, j] >= hash_C[:, j+1])
                    
                pop_masks = pop_masks[valid_indices]
                
                if pop_masks.shape[0] == 0:
                    continue

            valid_masks_checked += pop_masks.shape[0]
            mses = evaluate_batch(J_target, pop_masks, n, m, steps=400, lr=0.15)
            
            best_mse_in_chunk = mses.min().item()
            best_idx = mses.argmin().item()
            
            if best_mse_in_chunk < best_mse_for_k:
                best_mse_for_k = best_mse_in_chunk
                best_mask_for_k = pop_masks[best_idx].clone()
         
        if best_mse_for_k <= TOLERANCE:
            print(f"num_edges: {k}, MSE: {best_mse_for_k:.2e}")
            # print(f"{time.time() - start_time:.2f} сек.")
            return best_mask_for_k

    return None


def finetune_best_mask(J_target, flat_mask, n, m, steps=1000, lr=0.1):
    pop_masks = flat_mask.unsqueeze(0)
    
    num_A_edges = n * (n - 1) // 2
    num_B_edges = m * (m - 1) // 2 if m > 1 else 0
    num_C_edges = n * m
    
    mask_A = get_batched_symmetric_mask(pop_masks[:, :num_A_edges], n)
    mask_B = get_batched_symmetric_mask(pop_masks[:, num_A_edges:num_A_edges+num_B_edges], m) if m > 0 else torch.empty(1, 0, 0)
    mask_C = pop_masks[:, -num_C_edges:].view(1, n, m) if m > 0 else torch.empty(1, n, 0)
    
    raw_A = torch.nn.Parameter(torch.randn(1, n, n))
    raw_B = torch.nn.Parameter(torch.randn(1, m, m)) if m > 0 else None
    raw_C = torch.nn.Parameter(torch.randn(1, n, m)) if m > 0 else None
    
    params = [p for p in [raw_A, raw_B, raw_C] if p is not None]
    optimizer = torch.optim.Adam(params, lr=lr)
    
    offdiag_mask = ~torch.eye(n, dtype=torch.bool, device=J_target.device)
    J_target_offdiag = J_target[offdiag_mask]
    
    for _ in range(steps):
        optimizer.zero_grad()
        val_A = 0.5 * (F.softplus(raw_A) + F.softplus(raw_A).transpose(1, 2)); A = val_A * mask_A
        if m > 0:
            val_B = 0.5 * (F.softplus(raw_B) + F.softplus(raw_B).transpose(1, 2)); val_C = F.softplus(raw_C)
            B = val_B * mask_B; C = val_C * mask_C
        else:
            B = torch.empty(1, 0, 0); C = torch.empty(1, n, 0)
            
        Y = batched_equivalent_laplacian(A, B, C)
        loss = ((Y[:, offdiag_mask] - J_target_offdiag)**2).mean(dim=1).sum()
        loss.backward()
        optimizer.step()

    print("A:\n", torch.round(A[0].detach(), decimals=4).numpy())
    if m > 0:
        print("\nC:\n", torch.round(C[0].detach(), decimals=4).numpy())
        if m > 1:
            print("\nB:\n", torch.round(B[0].detach(), decimals=4).numpy())
    print("\nMSE:", loss.item())


if __name__ == "__main__":
    n, m = 5, 2
    
    #torch.manual_seed(42)
    #c_true = torch.rand(n, m) * 2.0 + 0.5 
    
    #J_target = generate_kronecker_J(int(n ** 0.5), int(n ** 0.5))
    #J_target = generate_hankel_J(n)
    #J_target = generate_circulant_J(n)
    #J_target = generate_toeplitz_J(n)
    rho = 2
    #J_target = generate_dist_r_J(n, rho) / rho ** ( n - 1)
    J_target = generate_low_rank_J(n, m)

    print(J_target, n * (n - 1) / 2, n * (n - 1) / 2 + m * (m - 1) / 2 + n * m)
    best_mask = progressive_brute_force(J_target, n, m, max_edges_to_search=10)
    
    if best_mask is not None:
        finetune_best_mask(J_target, best_mask, n, m)