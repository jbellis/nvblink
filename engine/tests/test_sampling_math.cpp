#include "../src/sampling_math.hpp"
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
int main() {
 using namespace nvb;
 assert(splitmix64(0)==0xe220a8397b1dcdafULL);
 assert(splitmix64(1)==0x910a2dec89025cc1ULL);
 for(uint64_t i=0;i<10000;++i) { auto x=rng_u01(42,i,7); assert(x>0 && x<1); assert(x==rng_u01(42,i,7)); }
 const float sub=std::numeric_limits<float>::denorm_min();
 const float vals[]={-100.f,-1.f,-sub,-0.f,0.f,sub,1.f,100.f};
 for(unsigned i=0;i<sizeof(vals)/sizeof(*vals);++i) {
  float x=ordered_u32_to_float(float_to_ordered_u32(vals[i]));
  assert(x==vals[i] && std::signbit(x)==std::signbit(vals[i]));
  if(i) assert(float_to_ordered_u32(vals[i-1])<float_to_ordered_u32(vals[i]));
 }
}
