// Depth-tested instancing for the 10k public example. The small, named model
// uses the annotated canvas renderer. Its box renderer also works without WebGL.
import type { Box } from './chip';
export function batch(boxes: Box[]) {
  const texture = document.createElement('canvas');
  const gl = texture.getContext('webgl2', { alpha: true, antialias: true });
  if (!gl) return;
  const program = gl.createProgram()!;
  function shader(type: number, src: string) {
    const sh = gl!.createShader(type)!;
    gl!.shaderSource(sh, src);
    gl!.compileShader(sh);
    if (!gl!.getShaderParameter(sh, gl!.COMPILE_STATUS))
      throw new Error(gl!.getShaderInfoLog(sh) || 'Shader failed');
    gl!.attachShader(program, sh);
    gl!.deleteShader(sh);
  }
  shader(
    gl.VERTEX_SHADER,
    `#version 300 es
 layout(location=0) in vec3 vertex;
 layout(location=1) in vec3 lo;
 layout(location=2) in vec3 hi;
 layout(location=3) in float metal;
 uniform vec4 rot;
 uniform vec4 dims;
 uniform float pivot;
 uniform bool glass;
 out vec3 col;
 out vec2 uv;
 void main(){
   if(lo.z>=dims.z||(!glass && metal<.5)){gl_Position=vec4(2.,2.,2.,1.);return;}
   vec3 p=mix(lo,vec3(hi.xy,min(hi.z,dims.z)),vertex)-vec3(23.4,23.4,pivot);
   float x=p.x*rot.x-p.y*rot.y, y=p.x*rot.y+p.y*rot.x;
   gl_Position=vec4(x*dims.x,(p.z*rot.w-y*rot.z)*dims.y+dims.w,-(y*rot.w+p.z*rot.z)/70.,1.);
   int axis=gl_VertexID/12;
   uv=axis==0?vertex.yz:(axis==1?vertex.xz:vertex.xy);
   float brightness=axis==2?1.:axis==1?.76:.51;
   col=(metal>.5?vec3(.99,.62,.36):vec3(.38,.70,.69))*brightness;
 }`,
  );
  shader(
    gl.FRAGMENT_SHADER,
    `#version 300 es
 precision highp float;
 in vec3 col;in vec2 uv;out vec4 frag;
 void main(){vec2 edge=min(uv,1.-uv);frag=vec4(col*(.77+.23*smoothstep(.0,.09,min(edge.x,edge.y))),1.);}`,
  );
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error('Could not link batch');
  gl.useProgram(program);
  gl.enable(gl.DEPTH_TEST);
  function buffer(values: number[]) {
    gl!.bindBuffer(gl!.ARRAY_BUFFER, gl!.createBuffer());
    gl!.bufferData(gl!.ARRAY_BUFFER, new Float32Array(values), gl!.STATIC_DRAW);
  }
  const mesh: number[] = [];
  for (let axis = 0; axis < 3; axis++)
    for (let s = 0; s < 2; s++)
      for (const corner of [0, 1, 2, 2, 1, 3]) {
        const v = [0, 0, 0];
        v[axis] = s;
        v[(axis + 1) % 3] = corner & 1;
        v[(axis + 2) % 3] = corner >> 1;
        mesh.push(...v);
      }
  buffer(mesh);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
  buffer(boxes.flatMap((b) => [...(b.slice(2) as number[]), b[0]]));
  for (let i = 1; i < 4; i++) {
    gl.enableVertexAttribArray(i);
    gl.vertexAttribPointer(i, i === 3 ? 1 : 3, gl.FLOAT, false, 28, (i - 1) * 12);
    gl.vertexAttribDivisor(i, 1);
  }
  const loc = (s: string) => gl.getUniformLocation(program, s);
  const rot = loc('rot'),
    dims = loc('dims'),
    pivot = loc('pivot'),
    glass = loc('glass');
  return (
    ctx: CanvasRenderingContext2D,
    a: number,
    t: number,
    scale: number,
    center: number,
    top: number,
    show: boolean,
    cy: number,
  ) => {
    if (gl.isContextLost()) return false;
    const { width: w, height: h } = ctx.canvas;
    if (texture.width !== w || texture.height !== h) {
      texture.width = w;
      texture.height = h;
      gl.viewport(0, 0, w, h);
    }
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.uniform4f(rot, Math.cos(a), Math.sin(a), Math.sin(t), Math.cos(t));
    gl.uniform4f(dims, (2 * scale) / w, (2 * scale) / h, top, 1 - (2 * cy) / h);
    gl.uniform1f(pivot, center);
    gl.uniform1i(glass, +show);
    gl.drawArraysInstanced(gl.TRIANGLES, 0, 36, boxes.length);
    ctx.drawImage(texture, 0, 0);
    return true;
  };
}
