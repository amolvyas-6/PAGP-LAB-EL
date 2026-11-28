const vertex = `
attribute vec3 position;
uniform vec2 orbit;
uniform float distance;
uniform float aspect;
uniform float pixelRatio;
varying vec3 tint;
void main() {
  float cy = cos(orbit.x), sy = sin(orbit.x);
  float cp = cos(orbit.y), sp = sin(orbit.y);
  float x = cy * position.x + sy * position.z;
  float z = -sy * position.x + cy * position.z;
  float y = cp * position.y - sp * z;
  float depth = distance - (sp * position.y + cp * z);
  gl_Position = vec4(2.0 * x / max(aspect, 1.0), 2.0 * y * min(aspect, 1.0), 0.0, depth);
  gl_PointSize = pixelRatio * clamp(15.0 / max(depth, 0.5), 1.8, 6.5);
  float warm = clamp(position.x * .25 + .4, 0.0, 1.0);
  tint = mix(vec3(1., .53, .29), vec3(.83, .94, .55), warm);
}`;

const fragment = `
precision mediump float;
varying vec3 tint;
void main() {
  float radius = length(gl_PointCoord - vec2(.5)) * 2.0;
  float intensity = 1.0 - smoothstep(.12, 1.0, radius);
  gl_FragColor = vec4(tint, intensity * .83);
}`;

function shader(gl, type, source) {
  const obj = gl.createShader(type);
  gl.shaderSource(obj, source);
  gl.compileShader(obj);
  if (!gl.getShaderParameter(obj, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(obj));
  return obj;
}

export function particles(canvas) {
  const gl = canvas.getContext("webgl", { antialias: false });
  if (!gl) throw new Error("WebGL is unavailable. Enable hardware acceleration or try a browser with WebGL.");
  const program = gl.createProgram();
  gl.attachShader(program, shader(gl, gl.VERTEX_SHADER, vertex));
  gl.attachShader(program, shader(gl, gl.FRAGMENT_SHADER, fragment));
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
  gl.useProgram(program);
  const pointBuffer = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, pointBuffer);
  const location = gl.getAttribLocation(program, "position");
  gl.enableVertexAttribArray(location);
  gl.vertexAttribPointer(location, 3, gl.FLOAT, false, 0, 0);
  const uniforms = Object.fromEntries(["orbit", "distance", "aspect", "pixelRatio"].map(
    name => [name, gl.getUniformLocation(program, name)],
  ));
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.SRC_ALPHA, gl.ONE);
  gl.clearColor(33 / 255, 37 / 255, 28 / 255, 1);
  let count = 0;
  let yaw = 0.2, pitch = -0.32, distance = 6.5;
  let pointer = null;

  function render() {
    const ratio = Math.min(2, window.devicePixelRatio || 1);
    const width = Math.round(canvas.clientWidth * ratio);
    const height = Math.round(canvas.clientHeight * ratio);
    if (!width || !height) return;
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    gl.viewport(0, 0, width, height);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.uniform2f(uniforms.orbit, yaw, pitch);
    gl.uniform1f(uniforms.distance, distance);
    gl.uniform1f(uniforms.aspect, width / height);
    gl.uniform1f(uniforms.pixelRatio, ratio);
    gl.drawArrays(gl.POINTS, 0, count);
  }

  function rotate(dx, dy) {
    yaw += dx;
    pitch = Math.max(-1.5, Math.min(1.5, pitch + dy));
    render();
  }

  function zoom(factor) {
    distance = Math.max(0.8, Math.min(90, distance * factor));
    render();
  }

  canvas.addEventListener("pointerdown", event => {
    if (event.button !== 0) return;
    canvas.setPointerCapture(event.pointerId);
    pointer = [event.clientX, event.clientY];
  });
  canvas.addEventListener("pointermove", event => {
    if (!pointer) return;
    rotate((event.clientX - pointer[0]) / 170, (event.clientY - pointer[1]) / 170);
    pointer = [event.clientX, event.clientY];
  });
  for (const name of ["pointerup", "pointercancel", "lostpointercapture"]) {
    canvas.addEventListener(name, () => { pointer = null; });
  }
  canvas.addEventListener("wheel", event => {
    event.preventDefault();
    zoom(Math.exp(Math.sign(event.deltaY) * 0.12));
  }, { passive: false });
  canvas.addEventListener("keydown", event => {
    const actions = {
      ArrowLeft: () => rotate(-.1, 0), ArrowRight: () => rotate(.1, 0),
      ArrowUp: () => rotate(0, -.1), ArrowDown: () => rotate(0, .1),
      "+": () => zoom(.85), "=": () => zoom(.85), "-": () => zoom(1.17),
    };
    if (!actions[event.key]) return;
    event.preventDefault();
    actions[event.key]();
  });
  new ResizeObserver(render).observe(canvas);
  return {
    draw(points) {
      count = points.length / 3;
      gl.bufferData(gl.ARRAY_BUFFER, points, gl.DYNAMIC_DRAW);
      render();
    },
    zoom,
  };
}
