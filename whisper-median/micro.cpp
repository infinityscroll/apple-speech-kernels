#include "kernels.h"
#include <chrono>
#include <random>
#include <vector>
#include <string>
#include <cstring>
#include <cassert>
#include <cstdio>
using namespace std;
using Clock=chrono::steady_clock;

void ref(const float* p,float* d,int n){
  for(int j=0;j<n;++j) {
    float w[7];
    for(int k=-3;k<=3;++k){
      int id=abs(j+k);
      w[k+3]=p[id<n?id:2*n-id-2];
    }
    nth_element(w,w+3,w+7);
    d[j]=w[3];
  }
}

template<int impl> __attribute__((noinline)) void run(const float* p,float* d,int n,int r){
  for(int row=0;row<r;row++){
    if(!m7::row<impl>(p,d,n)) ref(p,d,n);
    p+=n;d+=n;
  }
}

int main(){
  using Fn=void(*)(const float*,float*,int,int);
  Fn fns[]={run<0>,run<1>,run<2>,run<3>,run<4>,run<5>,run<6>,run<7>};
  mt19937 gen(3572);
  for(int n=4;n<=1501;n++) {
    vector<float>x(n),y(n),z(n);
    for(int j=0;j<n;++j)x[j]=int(gen()%31)-15;
    ref(x.data(),y.data(),n);
    for(auto fn:fns) {fn(x.data(),z.data(),n,1);assert(memcmp(y.data(),z.data(),n*4)==0);}
  }
  for(int w=0;w<256;w++) {
    float p[16],q[8],r[16];
    for(int j=0;j<16;j++)p[j]=(w>>(j%8))&1;
    ref(p,r,16);
    m7::dual<1>(p,q);assert(memcmp(r+3,q,32)==0);
    m7::dual<2>(p,q);assert(memcmp(r+3,q,32)==0);
  }
  for(int n:{320,992,1500}) {
    int rows=512;
    vector<float> x(n*rows),z(x.size());
    for(auto& a:x)a=double(gen())/4294967296.;
    for(int t=0;t<9;t++)for(int j=0;j<8;j++){
      int k=(j+t)%8;
      auto a=Clock::now();
      for (int r=0;r<10;r++)fns[k](x.data(),z.data(),n,rows);
      auto b=Clock::now();
      printf("%d %d %d %.5f %.5f\n",n,t,k,chrono::duration<double,nano>(b-a).count()/(10*rows*n),z[t]);
    }
  }
  return 0;
}
