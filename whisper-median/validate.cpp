#define main example_main
#include "micro.cpp"
#undef main
#include <fstream>
#include <limits>

struct Tensor {
  int64_t rows,depth;
  std::vector<float> x;
};
int main(int argc,char**) {
  ifstream io("tensors.bin",ios::binary);
  assert(io);
  vector<Tensor> cases;
  for (int j=0;j<43;++j) {
    int64_t shape[2];
    io.read((char*)shape,sizeof(shape));
    assert(io && shape[0]>0 && shape[1]>0 && shape[1]<=1500);
    Tensor tensor{shape[0],shape[1],vector<float>(shape[0]*shape[1])};
    io.read((char*)tensor.x.data(),tensor.x.size()*sizeof(float));
    assert(io);
    if(j>=3)cases.emplace_back(std::move(tensor));
  }
  assert(io.peek()==EOF && cases.size()==40);
  using Fn=void(*)(const float*,float*,int,int);
  Fn fns[]={run<0>,run<1>,run<7>,run<6>};
  const char* names[]={"network","paired","noswap","rolling"};
  for(size_t i=0;i<cases.size();++i) {
    auto& t=cases[i];
    auto z=t.x;
    auto y=t.x;
    for(int j=0;j<t.rows;++j) {
      const float* p=t.x.data()+j*t.depth;
      ref(p,z.data()+j*t.depth,t.depth);
    }
    int declined=0;
    for(int j=0;j<t.rows;++j)if(!m7::regular(t.x.data()+j*t.depth,t.depth))++declined;
    for(auto fn:fns) {
      fn(t.x.data(),y.data(),t.depth,t.rows);
      assert(memcmp(y.data(),z.data(),y.size()*sizeof(float))==0);
    }
    for(int r=0;r<12;++r) {
      for(int j=0;j<4;++j) {
        int k=(j+r+i)%4;
        const auto begin=Clock::now();
        for(int q=0;q<10;++q)fns[k](t.x.data(),y.data(),t.depth,t.rows);
        const auto end=Clock::now();
        assert(memcmp(y.data(),z.data(),y.size()*sizeof(float))==0);
        printf("{\"i\":%zu,\"r\":%d,\"method\":\"%s\",\"n\":%zu,\"rows\":%lld,\"declined\":%d,\"elapsed\":%.1f}\n",
               i,r,names[k],y.size(),(long long)t.rows,declined,chrono::duration<double,nano>(end-begin).count()/10);
      }
    }
  }
}
