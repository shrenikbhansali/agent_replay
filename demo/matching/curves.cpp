// Cumulative first maximum. The last column records the unattainable oracle.
// In: byte ranks from 1..32, labels 0 or 1, shape model/slot/question.
// Out: integer counts, never floating-point trajectories.
#include <algorithm>
#include <cstdint>
#include <cstddef>

using Byte = std::uint8_t;
using Count = std::uint16_t;

template <bool shared>
static inline void evaluate(int n, int m, int k, const Byte* scores, const Byte* truth,
                            const Byte* order, Count* counts) {
    alignas(64) Byte highest[512], correct[512];
    for (int b=0; b<=m; ++b) {
        std::fill_n(highest,n,0);
        std::fill_n(correct,n,0);
        const Byte* model = b==m ? truth : scores + b*k*n;
        for (int j=0; j<k; ++j) {
            int sum=0;
            if constexpr(shared) {
                const Byte* current = model+order[j]*n;
                const Byte* label = truth+order[j]*n;
                #pragma omp simd reduction(+:sum)
                for (int i=0; i<n; ++i) {
                    // On equal rank the earlier position remains the first maximum.
                    const bool take = current[i]>highest[i];
                    correct[i] = take ? label[i] : correct[i];
                    highest[i] = std::max(highest[i],current[i]);
                    sum+=correct[i];
                }
            } else {
                const Byte* places = order+j*n;
                #pragma omp simd reduction(+:sum)
                for (int i=0; i<n; ++i) {
                    const int h=places[i]*n+i;
                    const Byte rank = model[h];
                    correct[i] = rank>highest[i] ? truth[h] : correct[i];
                    highest[i] = std::max(highest[i],rank);
                    sum+=correct[i];
                }
            }
            counts[b*k+j]=static_cast<Count>(sum);
        }
    }
}
extern "C" int trajectories(int n,int m,int k,int samples,int common,const Byte* scores,
                            const Byte* truth,const Byte* slots,Count* curves) {
    if(n<1 || n>512 || m<1 || m>100 || k<1 || k>32 || samples<1) return -1;
    #pragma omp parallel for schedule(static)
    for (int t=0; t<samples; ++t) {
        Count* out = curves + std::size_t(t)*(m+1)*k;
        if (common) evaluate<true>(n,m,k,scores,truth,slots+std::size_t(t)*k,out);
        else evaluate<false>(n,m,k,scores,truth,slots+std::size_t(t)*k*n,out);
    }
    return 0;
}
