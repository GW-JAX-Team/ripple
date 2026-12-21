// Derived from ripple's LALSuite-based aligned models, modified 2026-12-21.
// See NOTICE.md and LICENSE. Coefficient layout is defined by native._pack.
#pragma once
#include <cmath>
#include <cstdint>
#include "xla/ffi/api/ffi.h"
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define RIPPLE_LOCAL __device__
#else
#define RIPPLE_LOCAL inline
#endif

namespace ripple_native {
namespace ffi = xla::ffi;
using Buffer = ffi::Buffer<ffi::F64>;
constexpr double pi = 3.14159265358979323846;

#include "ripple_coefficients.inc"

template<int Part=0>
RIPPLE_LOCAL void prepare(const double* p, int width, const double* rd,
                          const double* damp, double* out, int row) {
  if (width==9) pack7<Part>(p+9*row,rd,damp,out+64*row);
  else pack9<Part>(p+11*row,rd,damp,out+81*row);
}

#ifdef __CUDACC__
__global__ void coefficients(const double* p, int width, const double* rd,
                             const double* damp, double* out, int rows) {
  const int row=blockIdx.x*blockDim.x+threadIdx.x;
  if (row<rows) prepare(p,width,rd,damp,out,row);
}
#endif

ffi::Error pack(
#ifdef __CUDACC__
    cudaStream_t stream,
#endif
    Buffer params, Buffer rd, Buffer damp, ffi::Result<Buffer> out) {
  const auto shape=params.dimensions();
  const auto rank=shape.size();
  if (rank!=1 && rank!=2) return ffi::Error::InvalidArgument("Expected one optional walker axis");
  const auto rows=rank==2 ? shape[0] : 1, width=shape[rank-1];
  auto valid=[&](auto d,int n,int batch) {
    return d.size()==rank && d[rank-1]==n && (rank==1 || d[0]==batch);
  };
  if (rows<1 || rows>65535 || (width!=9 && width!=11) ||
      !valid(rd.dimensions(),qnm_size,1) || !valid(damp.dimensions(),qnm_size,1) ||
      !valid(out->dimensions(),width==9 ? 64 : 81,rows))
    return ffi::Error::InvalidArgument("Inconsistent aligned coefficient dimensions");
#ifdef __CUDACC__
  coefficients<<<(rows+63)/64,64,0,stream>>>(params.typed_data(),width,rd.typed_data(),
      damp.typed_data(),out->typed_data(),rows);
  const auto status=cudaGetLastError();
  if (status!=cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(status));
#else
#ifdef _OPENMP
#pragma omp parallel for if(rows>1)
#endif
  for (int row=0;row<rows;++row)
    prepare(params.typed_data(),width,rd.typed_data(),damp.typed_data(),out->typed_data(),row);
#endif
  return ffi::Error::Success();
}

RIPPLE_LOCAL double blend(double f, double join, double left, double right) {
  return f == join ? 0.5*(left+right) : (f<join ? left : right);
}

// Only the amplitude setup warp writes these fields. Keep ripple's
// different rounding orders for the amplitude and tidal phase masses.
struct MassPowers {
  double u, inv_amplitude, root, pi_root, inv_pi_root, log_m, log_pi_m,
         m34, inv_m, inv_eta, pref, tidal_amp, tidal_power;
};

RIPPLE_LOCAL MassPowers mass_powers(const double* c,bool tidal) {
  const double a=c[53],m=tidal ? c[62] : a, pm=pi*m;
  const double u=cbrt(a), root=cbrt(pm);
  return {u,1./(a*sqrt(u)),tidal ? cbrt(m) : u,root,1./root,log(m),log(pm),
          sqrt(m*sqrt(m)),1./m,1./c[54],3./(128.*c[54]),
          tidal ? pm*pm*sqrt(root) : 0.,tidal ? pow(pm,2.*2.89/3.) : 0.};
}

// The mixed edge evaluator reuses roots for related powers. Keep the
// default expression order for the full precision waveform and refits.
template<bool Reuse=false,bool Factored=false>
RIPPLE_LOCAL void point(const double* c, bool tidal, double f, double& amp, double& phase,
                        const MassPowers* m=nullptr, const double* edge=nullptr, int n=0) {
  static_assert(!Factored || Reuse);
  // edge points to this frequency in row zero of frequency_powers.
  // Consecutive lanes access contiguous elements of each row.
  const double *join=c+19, *pn=c+25, *a=c+35, *mid=c+44, *offset=c+49;
  const double mass=c[53], eta=c[54], total=c[62];
  const double rd=join[4]*mass, damp=join[5]*mass;
  const double x=f*mass, u=Factored ? m->u*edge[n] : Reuse ? cbrt(x) : pow(x,1./3.);
  double ins=0, middle=0, ring=0;
  if (f<=join[2]) {
    double poly=a[8];
    for (int i=7;i>=1;--i) poly=a[i]+u*poly;
    ins=a[0]+u*u*poly;
  }
  if (f>=join[2] && f<=join[3])
    middle=mid[0]+x*(mid[1]+x*(mid[2]+x*(mid[3]+x*mid[4])));
  if (f>=join[3] && f<c[55]) {
    const double w=damp*c[6], dx=x-rd;
    ring=exp(-dx*c[5]/w)*(w*c[4])/(dx*dx+w*w);
  }
  amp=c[56]*(Factored ? m->inv_amplitude*edge[4*n] : Reuse ? 1./(x*sqrt(u)) : pow(x,-7./6.))*blend(f,join[2],ins,blend(f,join[3],middle,ring));

  const double y=tidal ? f*total : x;
  const double iy=Factored ? m->inv_m*edge[6*n] : 0.;
  const double root=Factored ? m->pi_root*edge[n] : Reuse ? cbrt(pi*y) : 0.;
  ins=middle=ring=0;
  if (f<=join[0]) {
    const double v=Reuse ? root : pow(pi*y,1./3.), lv=Factored ? (m->log_pi_m+edge[3*n])/3. : log(v);
    const double inv=Factored ? m->inv_pi_root*edge[2*n] : Reuse ? 1./v : 0., inv2=inv*inv;
    double tf=pn[0]*(Reuse ? inv2*inv2*inv : pow(pi*y,-5./3.))+pn[1]*(Reuse ? inv2*inv2 : pow(pi*y,-4./3.))+(Factored ? pn[2]*iy/pi : pn[2]/(pi*y))
        +pn[3]*(Reuse ? inv2 : pow(pi*y,-2./3.))+(Factored ? pn[4]*inv : pn[4]/v)+pn[5]*lv+pn[6]
        +pn[7]*lv*v+pn[8]*v+pn[9]*(Reuse ? v*v : pow(pi*y,2./3.));
    if (tidal) tf+=(Factored ? c[64]*inv : c[64]/v)+c[65]*v;
    const double yroot=Factored ? m->root*edge[n] : Reuse ? (tidal ? cbrt(y) : u) : 0.;
    const double higher=c[7]*y+0.75*c[8]*(Reuse ? y*yroot : pow(y,4./3.))+0.6*c[9]*(Reuse ? y*yroot*yroot : pow(y,5./3.))+0.5*c[10]*y*y;
    ins=tf*(Factored ? m->pref : 3./(128.*eta))-pi/4.+(Factored ? higher*m->inv_eta : higher/eta);
  }
  if (f>=join[0] && f<=join[1]) {
    const double ly=Factored ? m->log_m+edge[3*n] : log(y);
    const double inv3=Factored ? iy*iy*iy : Reuse ? 1./(y*y*y) : pow(y,-3.);
    const double z=c[11]*y+c[12]*ly-c[13]*inv3/3.;
    middle=(Factored ? z*m->inv_eta : z/eta)+offset[1]*y+offset[0];
  }
  if (f>=join[1]) {
    const double y34=Factored ? m->m34*edge[5*n] : pow(y,0.75);
    const double z=c[14]*y-(Factored ? c[15]*iy : c[15]/y)+4.*c[16]*y34/3.+
          c[17]*atan((y-c[18]*rd)/damp);
    ring=(Factored ? z*m->inv_eta : z/eta)+offset[2]+offset[3]*y;
  }
  const double raw=blend(f,join[0],ins,blend(f,join[1],middle,ring));
  double psi=f<c[63] ? raw-(c[59]*(f*total-c[57]*total)+c[58])+2*pi*f*c[60]-2*c[61] : 2*pi;
  if (tidal) {
    const double t=Reuse ? root*root : pow(pi*total*f,2./3.), t2=t*t;
    const double t15=Reuse ? pi*y : pow(t,1.5), t25=Reuse ? t*t15 : pow(t,2.5);
    const double t325=Factored ? m->tidal_amp*edge[7*n] : Reuse ? t*t*t*sqrt(sqrt(t)) : pow(t,3.25);
    const double t289=Factored ? m->tidal_power*edge[8*n] : pow(t,2.89);
    amp+=c[68]*t325*(1+c[70]*t+c[71]*t289)/(1+c[72]*t2*t2);
    const double begin=c[66], end=1.2*begin;
    if (f>=end) amp=0;
    else if (f>begin) {
      const double z=(end-begin)/(f-begin)+(end-begin)/(f-end);
      amp*=1./(1.+exp(-z));
    }
    const double num=1+c[73]*t+c[74]*t15+c[75]*t2+c[76]*t25+c[77]*t2*t;
    const double den=1+c[78]*t+c[79]*t15+c[80]*t2;
    psi+=c[69]*t25*(num/den)+c[67]*t;
  }
  phase=-psi;
}

// Single-precision phasor for relative bins. Reduce cycles before the
// cast so a long inspiral does not lose its fractional phase. The caller
// supplies the matching inverse strain unit in its complex fiducials.
constexpr double edge_unit=1.e-22;
template<bool Factored=false>
RIPPLE_LOCAL void mixed_edge(const double* coeff,bool tidal,double frequency,
                             float& re,float& im,const MassPowers* m=nullptr,
                             const double* edge=nullptr,int n=0) {
  double amplitude,phase;
  point<true,Factored>(coeff,tidal,frequency,amplitude,phase,m,edge,n);
  const float angle=float(phase-(2*pi)*nearbyint(phase/(2*pi)));
  const float scale=float(amplitude/edge_unit);
  re=scale*cosf(angle);
  im=scale*sinf(angle);
}

#ifdef __CUDACC__
__global__ void evaluate(const double* f,const double* c,int64_t n,int64_t size,
                         double* amp,double* phase) {
  const int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
  const int64_t row=blockIdx.y, k=row*n+i;
  if (i<n) point(c+row*size,size==81,f[i],amp[k],phase[k]);
}
#endif

ffi::Error run(
#ifdef __CUDACC__
    cudaStream_t stream,
#endif
    Buffer f,Buffer coeff,ffi::Result<Buffer> amp,ffi::Result<Buffer> phase) {
  const auto shape=coeff.dimensions();
  const auto rank=shape.size();
  if (rank!=1 && rank!=2) return ffi::Error::InvalidArgument("Expected one optional walker axis");
  const int64_t rows=rank==2 ? shape[0] : 1, size=shape[rank-1];
  if (rows<1 || rows>65535 || (size!=64 && size!=81) || f.dimensions().size()!=rank ||
      (rank==2 && f.dimensions()[0]!=1))
    return ffi::Error::InvalidArgument("Expected shared frequency grid and aligned coefficients");
  const int64_t n=f.dimensions()[rank-1];
  auto valid=[&](auto d){return d.size()==rank && d[rank-1]==n && (rank==1 || d[0]==rows);};
  if (n<1 || n>2147483647 || !valid(amp->dimensions()) || !valid(phase->dimensions()))
    return ffi::Error::InvalidArgument("Inconsistent aligned outputs");
#ifdef __CUDACC__
  evaluate<<<dim3((n+255)/256,rows),256,0,stream>>>(f.typed_data(),coeff.typed_data(),n,size,
                                                  amp->typed_data(),phase->typed_data());
  const auto status=cudaGetLastError();
  if (status!=cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(status));
#else
#ifdef _OPENMP
#pragma omp parallel for if(rows>1)
#endif
  for (int64_t row=0;row<rows;++row)
    for (int64_t i=0;i<n;++i)
      point(coeff.typed_data()+row*size,size==81,f.typed_data()[i],
            amp->typed_data()[row*n+i],phase->typed_data()[row*n+i]);
#endif
  return ffi::Error::Success();
}
}  // namespace ripple_native
#undef RIPPLE_LOCAL

#ifdef __CUDACC__
#define RIPPLE_BIND xla::ffi::Ffi::Bind().Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
#else
#define RIPPLE_BIND xla::ffi::Ffi::Bind()
#endif
XLA_FFI_DEFINE_HANDLER_SYMBOL(ripple_aligned, ripple_native::run,
    RIPPLE_BIND.Arg<ripple_native::Buffer>().Arg<ripple_native::Buffer>()
        .Ret<ripple_native::Buffer>().Ret<ripple_native::Buffer>());
XLA_FFI_DEFINE_HANDLER_SYMBOL(ripple_coefficients, ripple_native::pack,
    RIPPLE_BIND.Arg<ripple_native::Buffer>().Arg<ripple_native::Buffer>()
        .Arg<ripple_native::Buffer>().Ret<ripple_native::Buffer>());
#undef RIPPLE_BIND
