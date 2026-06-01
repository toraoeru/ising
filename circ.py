import torch
import torch.nn.functional as F
import itertools
import time
import math

def get_batches(iterable, batch_size):
    iterator = iter(iterable)
    while chunk := list(itertools.islice(iterator, batch_size)):
        yield chunk


def get_circulant_mappings(n, device):
    N_sym = n // 2 
    
    map_sym = torch.zeros((N_sym, n), device=device)
    for i in range(1, N_sym + 1):
        idx = i - 1
        map_sym[idx, i] = 1.0
        if i != n - i: 
            map_sym[idx, n - i] = 1.0
            
    map_C = torch.eye(n, device=device)
    return map_sym, N_sym, map_C
 

def evaluate_spectral_batch(y_target, pop_masks, map_sym, N_sym, n, steps=400, lr=0.15, gamma=1e-4):
    pop_size = pop_masks.shape[0]
    device = y_target.device
    
    mask_a = pop_masks[:, :N_sym]
    mask_b = pop_masks[:, N_sym : 2*N_sym]
    mask_c = pop_masks[:, 2*N_sym : 2*N_sym + n]
    
    raw_A = torch.nn.Parameter(torch.randn(pop_size, N_sym, device=device))
    raw_B = torch.nn.Parameter(torch.randn(pop_size, N_sym, device=device))
    raw_C = torch.nn.Parameter(torch.randn(pop_size, n, device=device))
    
    optimizer = torch.optim.Adam([raw_A, raw_B, raw_C], lr=lr)
    d_J = y_target.sum()
    lambda_J = torch.fft.fft(y_target).real.unsqueeze(0) # (1, n)
    
    for _ in range(steps):
        optimizer.zero_grad()
        
        val_a = F.softplus(raw_A) * mask_a
        val_b = F.softplus(raw_B) * mask_b
        val_c = F.softplus(raw_C) * mask_c

        a = val_a @ map_sym
        b = val_b @ map_sym
        c = val_c  

        d_A = a.sum(dim=1, keepdim=True)
        d_B = b.sum(dim=1, keepdim=True)
        d_C = c.sum(dim=1, keepdim=True)
        
        lambda_A = torch.fft.fft(a, dim=1).real
        lambda_B = torch.fft.fft(b, dim=1).real
        lambda_C = torch.fft.fft(c, dim=1) 
        
        beta = d_B + d_C
        denom = beta - lambda_B + 1e-8 
        num = lambda_C.real**2 + lambda_C.imag**2 
        
        delta = (d_J - lambda_J) - d_A - d_C + lambda_A + (num / denom)
        mse_per_item = (delta**2).sum(dim=1)
        l1_penalty = d_A.sum() + d_B.sum() + d_C.sum()
        
        loss = mse_per_item.sum() + gamma * l1_penalty
        loss.backward()
        optimizer.step()
    return mse_per_item.detach()


def progressive_spectral_bruteforce(y_target, n, max_edges=12, batch_size=5000):
    device = y_target.device
    map_sym, N_sym, _ = get_circulant_mappings(n, device)
    total_edges = N_sym + N_sym + n
    TOLERANCE = 1e-8
    start_time = time.time()
    
    for k in range(0, min(max_edges, total_edges) + 1):
        combinations = itertools.combinations(range(total_edges), k)
        num_combinations = math.comb(total_edges, k)
        
        best_mse_for_k = float('inf')
        best_mask_for_k = None
        
        for chunk in get_batches(combinations, batch_size):
            pop_masks = torch.zeros(len(chunk), total_edges, dtype=torch.float32, device=device)
            for row, indices in enumerate(chunk):
                pop_masks[row, list(indices)] = 1.0
                
            mses = evaluate_spectral_batch(y_target, pop_masks, map_sym, N_sym, n, steps=400)
            
            best_mse_in_chunk = mses.min().item()
            best_idx = mses.argmin().item()
            
            if best_mse_in_chunk < best_mse_for_k:
                best_mse_for_k = best_mse_in_chunk
                best_mask_for_k = pop_masks[best_idx].clone()
       
    return best_mask_for_k, map_sym, N_sym


def make_symmetric(v):
    n = v.shape[0]
    v_sym = v.clone()
    v_sym[0] = 0.0
    for i in range(1, n // 2 + 1):
        v_sym[n - i] = v_sym[i]
    return v_sym


def make_circulant_matrix(v):
    n = v.shape[0]
    i = torch.arange(n).unsqueeze(1)
    j = torch.arange(n).unsqueeze(0)
    idx = (j - i) % n
    return v[idx]


def finetune_and_verify(y_target, flat_mask, map_sym, N_sym, n, steps=1000):
    device = y_target.device
    pop_masks = flat_mask.unsqueeze(0)
    
    mask_a = pop_masks[:, :N_sym]
    mask_b = pop_masks[:, N_sym : 2*N_sym]
    mask_c = pop_masks[:, 2*N_sym:]
    
    raw_A = torch.nn.Parameter(torch.randn(1, N_sym, device=device))
    raw_B = torch.nn.Parameter(torch.randn(1, N_sym, device=device))
    raw_C = torch.nn.Parameter(torch.randn(1, n, device=device))
    
    optimizer = torch.optim.Adam([raw_A, raw_B, raw_C], lr=0.1)
    
    d_J = y_target.sum()
    lambda_J = torch.fft.fft(y_target).real.unsqueeze(0)
    
    for _ in range(steps):
        optimizer.zero_grad()
        a = (F.softplus(raw_A) * mask_a) @ map_sym
        b = (F.softplus(raw_B) * mask_b) @ map_sym
        c = (F.softplus(raw_C) * mask_c)
        
        d_A, d_B, d_C = a.sum(), b.sum(), c.sum()
        lambda_A, lambda_B = torch.fft.fft(a).real, torch.fft.fft(b).real
        lambda_C = torch.fft.fft(c)
        
        denom = (d_B + d_C) - lambda_B + 1e-8
        num = lambda_C.real**2 + lambda_C.imag**2
        delta = (d_J - lambda_J) - d_A - d_C + lambda_A + (num / denom)
        
        loss = (delta**2).sum() + 1e-5 * (d_A + d_B + d_C)
        loss.backward()
        optimizer.step()

    A_mat = make_circulant_matrix(a[0])
    B_mat = make_circulant_matrix(b[0])
    C_mat = make_circulant_matrix(c[0])
    J_mat = make_circulant_matrix(y_target)
    
    D_A = torch.diag(A_mat.sum(dim=1))
    D_B = torch.diag(B_mat.sum(dim=1))
    D_C = torch.diag(C_mat.sum(dim=1))
    D_J = torch.diag(J_mat.sum(dim=1))
    
    L_J = D_J - J_mat
    eps = 1e-6
    I_mat = torch.eye(n, device=device)
    M = D_B + D_C - B_mat + eps * I_mat
    
    L_Y = D_A + D_C - A_mat - C_mat @ torch.linalg.solve(M, C_mat.T)
    
    spatial_mse = F.mse_loss(L_Y, L_J).item()

    print("a:\n", torch.round(a[0].detach(), decimals=4).cpu().numpy())
    print("c:\n", torch.round(c[0].detach(), decimals=4).cpu().numpy())
    print("b:\n", torch.round(b[0].detach(), decimals=4).cpu().numpy())
    print(f"MSE: {spatial_mse:.2e}")
    
    threshold = 1e-4  
    edges_A = (A_mat > threshold).sum().item() // 2
    edges_B = (B_mat > threshold).sum().item() // 2
     
    edges_C = (C_mat > threshold).sum().item()
    
    total_edges = edges_A + edges_B + edges_C
    if total_edges > n * (n - 1) / 2 or edges_C == 0 or edges_B == 0:
        return True
    else:
        print(f"num_edges:    {total_edges}")
    return False


if __name__ == "__main__":
    n = 5
    run = True
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    while run:
        y_target = make_symmetric(torch.rand(n))
        print(y_target, n * (n - 1) / 2)
        best_mask, map_sym, N_sym = progressive_spectral_bruteforce(y_target, n)
        if best_mask is not None:
            run = finetune_and_verify(y_target, best_mask, map_sym, N_sym, n)