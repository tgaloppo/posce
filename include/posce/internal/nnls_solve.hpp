#pragma once

#include <cuda_runtime.h>

namespace posce
{

namespace internal
{

template <size_t N>
__device__ __forceinline__
bool solve_active_set_nnls(const float G[N][N], const float* rhs, int m, float* sol)
{
    bool  in_set[N];
    for (int a = 0; a < m; ++a)
    {
        in_set[a] = true;
        sol[a]    = 0.0f;
    }

    for (int step = 0; step < m; ++step)
    {
        int   sub[N];
        float A[N][N + 1];
        int   k = 0;
        for (int a = 0; a < m; ++a)
        {
            if (in_set[a])
            {
                sub[k++] = a;
            }
        }
        if (k == 0)
        {
            break;
        }

        for (int r = 0; r < k; ++r)
        {
            int ra = sub[r];
            for (int c = 0; c < k; ++c)
            {
                int ca = sub[c];
                A[r][c] = G[ra][ca] + ((r == c) ? 1e-9f * (1.0f + G[ra][ra]) : 0.0f);
            }
            A[r][k] = rhs[ra];
        }

        bool singular = false;
        for (int p = 0; p < k; ++p)
        {
            int   piv     = p;
            float max_val = fabsf(A[p][p]);
            for (int r = p + 1; r < k; ++r)
            {
                float v = fabsf(A[r][p]);
                if (v > max_val)
                {
                    max_val = v;
                    piv     = r;
                }
            }
            if (!(max_val > 1e-12f) || !isfinite(max_val))
            {
                // Drop linearly dependent constraint and retry
                in_set[sub[p]] = false;
                singular = true;
                break;
            }
            if (piv != p)
            {
                for (int c = p; c <= k; ++c)
                {
                    float tmp  = A[p][c];
                    A[p][c]    = A[piv][c];
                    A[piv][c]  = tmp;
                }
            }
            float inv_piv = 1.0f / A[p][p];
            for (int r = p + 1; r < k; ++r)
            {
                float factor = A[r][p] * inv_piv;
                for (int c = p + 1; c <= k; ++c)
                {
                    A[r][c] -= factor * A[p][c];
                }
            }
        }
        if (singular)
        {
            continue;
        }

        for (int a = 0; a < m; ++a)
        {
            sol[a] = 0.0f;
        }

        int   worst_a   = -1;
        float worst_val = 0.0f;
        for (int r = k - 1; r >= 0; --r)
        {
            float sum = A[r][k];
            for (int c = r + 1; c < k; ++c)
            {
                sum -= A[r][c] * sol[sub[c]];
            }
            float val = sum / A[r][r];
            sol[sub[r]] = val;
            if (val < worst_val)
            {
                worst_val = val;
                worst_a   = sub[r];
            }
        }

        if (worst_a < 0)
        {
            break; // All active multipliers >= 0
        }
        in_set[worst_a] = false;
    }

    bool any_pos = false;
    for (int a = 0; a < m; a++)
    {
        if (in_set[a] && isfinite(sol[a]) && sol[a] > 0.0f)
        {
            any_pos = true;
        }
        else
        {
            sol[a] = 0.0f;
        }
    }

    return any_pos;
}

} // namespace internal

} // namespace posce
