#version 330 core
in vec3 P,N;
in vec2 Tex;
out vec4 frag;
uniform sampler2D albedo;
uniform vec3 eye, pointPos, sunDir, spotPos, spotDir;
uniform vec3 power;
uniform float cone;
uniform int model, tabletop;
const float PI=3.14159265;

// GGX normal distribution, Schlick Fresnel and Smith visibility.
float geometry(float x,float k){
    return x/(x*(1.-k)+k);
}
vec3 shade(vec3 base,vec3 n,vec3 v,vec3 l){
    float nl=dot(n,l);
    if(nl<=0.) return vec3(0);
    float rv=max(dot(reflect(-l,n),v),0.);
    if(model==0) return base*nl + vec3(.58*pow(rv,48.));
    if(model==1){
        float band=nl<.24?.17:nl<.56?.46:nl<.84?.76:1.;
        return base*band+vec3(.24*step(.962,rv));
    }
    vec3 h=normalize(v+l);
    float nv=max(dot(n,v),.001), nh=max(dot(n,h),0.);
    float rough=.39, a2=pow(rough,4.);
    float d=nh*nh*(a2-1.)+1.;
    float D=a2/(PI*d*d);
    float k=pow(rough+1.,2.)/8.;
    float G=geometry(nl,k)*geometry(nv,k);
    float F=.04+.96*pow(1.-clamp(dot(v,h),0.,1.),5.);
    return ((1.-F)*base/PI + vec3(D*G*F/(4.*nv*nl)))*nl*PI;
}
float contact(vec2 center,vec2 radius){
    vec2 q=(P.xz-center)/radius;
    return 1.-.77*exp(-dot(q,q));
}
void main(){
    vec3 n=normalize(N), v=normalize(eye-P);
    if(dot(n,v)<0.) n=-n;
    vec3 base=texture(albedo,Tex).rgb;
    vec3 c=.115*base;
    vec3 L=pointPos-P;
    c+=shade(base,n,v,normalize(L))*vec3(1.,.67,.39)*power.x/(1.+dot(L,L));
    c+=shade(base,n,v,-sunDir)*vec3(.75,.87,1.)*power.y;
    L=spotPos-P;
    float mask=smoothstep(cos(cone),cos(.81*cone),dot(-normalize(L),spotDir));
    c+=shade(base,n,v,normalize(L))*vec3(1.,.91,.75)*mask*power.z/(1.+dot(L,L));
    if(tabletop==1){
        c*=contact(vec2(-1.18,-.64),vec2(.8))*contact(vec2(1.04,-.68),vec2(1.52,1.06))
          *contact(vec2(-.36,1.05),vec2(.52))*contact(vec2(.64,1.26),vec2(.43));
    }
    frag=vec4(pow(c/(1.+.32*c),vec3(1./2.2)),1);
}
