// 示例：大数加法骨架（供 GCC M 流程拆分演示）
#include <vector>
#include <string>

struct Big {
    std::vector<unsigned long long> v;
};

// 简单逐 limb 加法（base 2^64）
void add(Big& r, const Big& a, const Big& b) {
    unsigned long long carry = 0;
    size_t n = a.v.size();
    if (b.v.size() > n) n = b.v.size();
    r.v.resize(n + 1);
    for (size_t i = 0; i < n; ++i) {
        unsigned long long x = (i < a.v.size()) ? a.v[i] : 0;
        unsigned long long y = (i < b.v.size()) ? b.v[i] : 0;
        unsigned long long s = x + y + carry;
        carry = (s < x) ? 1 : 0;   // 进位检测
        r.v[i] = s;
    }
    r.v[n] = carry;
}

int main() { return 0; }
