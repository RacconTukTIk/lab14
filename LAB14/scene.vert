#version 330 core
layout(location=0) in vec3 position;
layout(location=1) in vec2 uv;
layout(location=2) in vec3 normal;
uniform mat4 vp;
out vec3 P, N;
out vec2 Tex;
void main(){
    P=position;
    N=normal;
    Tex=uv;
    gl_Position=vp*vec4(P,1);
}
