#include "kernels.h"
#include <vector>
#include <cassert>
#include <cstring>
#include <cstdio>
#include <cmath>
#include <limits>
#include <random>
#include <algorithm>
int main() {
  unsigned long long done=0;
  // All 2^16 patterns in the 16 sample span loaded by one rolling step.
  for(int pattern=0;pattern<65536;pattern++){
    float in[36]={},out[36];
    for(int i=0;i<16;i++)in[i+1]=float((pattern>>i)&1);
    bool ok=m7::row<6>(in,out,36);assert(ok);
    for(int j=4;j<12;j++) {
      int count=0;
      for(int i=j-3;i<=j+3;i++)count+=int(in[i]);
      assert(out[j]==float(count>=4));++done;
    }
  }
  std::mt19937 gen(192009);
  for(int n=4;n<=4097;n++){
    std::vector<float>x(n),y(n);
    for(auto& v:x)v=std::normal_distribution<float>{}(gen);
    bool used=m7::row<6>(x.data(),y.data(),n);
    if(n<25){assert(!used);continue;}
    assert(used);
    for(int j=0;j<n;j++){
      float w[7];
      for(int k=-3;k<=3;k++){int i=std::abs(j+k);w[k+3]=x[i<n?i:2*n-i-2];}
      std::sort(w,w+7);
      assert(y[j]==w[3]);++done;
    }
    for(float special:{-0.f,INFINITY,-INFINITY,NAN}){
      const size_t pos=gen()%n;const float save=x[pos];
      x[pos]=special;
      bool used=m7::row<6>(x.data(),y.data(),n);
      assert(!used);x[pos]=save;
    }
  }
  printf("Validated %llu rolling outputs. Declined short and exceptional rows.\n",done);
}
