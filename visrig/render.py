"""OpenGL drawing of stimulus frames (moderngl).

Every primitive is drawn as a full-screen triangle; a fragment shader decides per pixel whether
the pixel is inside the shape and what colour it gets. Shapes are tested in stimulus coordinates
(degrees, pixels or norm), so the same code draws in PsychoPy-linear degrees or with per-pixel
spherical correction. Colours are PsychoPy rgb (-1..1) mapped to (v + 1) / 2, like PsychoPy without
a gamma table; the background is mean grey (0).

The same Renderer draws into the stimulus window or into an offscreen framebuffer (self-test).
"""
from __future__ import annotations

import math

import numpy as np

from .geometry import Geometry

VERT = """
#version 330
in vec2 in_pos;
void main() { gl_Position = vec4(in_pos, 0.0, 1.0); }
"""

FRAG = """
#version 330
uniform vec2 u_res;        // framebuffer size (px)
uniform int u_kind;        // 0 fill, 1 rect, 2 ellipse, 3 grating, 4 image
uniform int u_space;       // 0 pixels, 1 linear degrees, 2 spherical degrees, 3 norm
uniform float u_ppd;       // pixels per degree (linear, PsychoPy)
uniform vec3 u_eye;        // eye x, y (px from screen centre), distance (px)
uniform vec2 u_center;
uniform vec2 u_size;
uniform float u_ori;       // degrees, clockwise (PsychoPy)
uniform vec3 u_color;      // -1..1
uniform float u_sf;
uniform float u_phase;
uniform float u_contrast;
uniform sampler2D u_tex;
uniform vec2 u_texmap;     // texture value -> -1..1: (scale, offset); uint8 textures use (2, -1)
out vec4 frag;
const float TWO_PI = 6.283185307179586;

void main() {
    vec2 pix = gl_FragCoord.xy - 0.5 * u_res;
    vec3 rgb = u_color;
    if (u_kind != 0) {
        vec2 p;
        if (u_space == 0) {
            p = pix;
        } else if (u_space == 3) {
            p = pix / (0.5 * u_res);
        } else if (u_space == 1) {
            p = pix / u_ppd;
        } else {
            vec3 v = vec3(pix.x - u_eye.x, pix.y - u_eye.y, u_eye.z);
            p = vec2(degrees(atan(v.x, v.z)), degrees(asin(v.y / length(v))));
            if (u_kind == 2 && abs(u_size.x - u_size.y) < 1e-4) {
                // circle of true visual angle: angular distance between pixel and centre directions
                float az = radians(u_center.x);
                float el = radians(u_center.y);
                vec3 c = vec3(cos(el) * sin(az), sin(el), cos(el) * cos(az));
                float ang = degrees(acos(clamp(dot(normalize(v), c), -1.0, 1.0)));
                if (ang > 0.5 * u_size.x) discard;
                frag = vec4(clamp((u_color + 1.0) * 0.5, 0.0, 1.0), 1.0);
                return;
            }
        }
        float th = radians(u_ori);
        float cs = cos(th);
        float sn = sin(th);
        vec2 d = p - u_center;
        vec2 l = vec2(cs * d.x - sn * d.y, sn * d.x + cs * d.y);
        vec2 hs = 0.5 * u_size;
        if (u_kind == 2) {
            vec2 q = l / hs;
            if (dot(q, q) > 1.0) discard;
        } else {
            if (abs(l.x) > hs.x || abs(l.y) > hs.y) discard;
        }
        if (u_kind == 3) {
            rgb = u_color * (u_contrast * sin(TWO_PI * (l.x * u_sf - u_phase)));
        } else if (u_kind == 4) {
            vec2 uv = l / u_size + 0.5;
            uv.y = 1.0 - uv.y;
            rgb = u_color * (texture(u_tex, uv).r * u_texmap.x + u_texmap.y);
        }
    }
    frag = vec4(clamp((rgb + 1.0) * 0.5, 0.0, 1.0), 1.0);
}
"""

KINDS = {"fill": 0, "rect": 1, "ellipse": 2, "grating": 3, "image": 4}


class Renderer:
    def __init__(self, ctx, size, geom: Geometry):
        import moderngl
        self.mgl = moderngl
        self.ctx = ctx
        self.size = (int(size[0]), int(size[1]))
        self.geom = geom
        self.prog = ctx.program(vertex_shader=VERT, fragment_shader=FRAG)
        vbo = ctx.buffer(np.array([-1, -1, 3, -1, -1, 3], dtype="f4").tobytes())
        self.vao = ctx.vertex_array(self.prog, [(vbo, "2f", "in_pos")])
        self.textures = {}         # name -> [texture, shape, index, smooth]
        self._u = {k: self.prog[k] for k in ("u_res", "u_kind", "u_space", "u_ppd", "u_eye", "u_center",
                                             "u_size", "u_ori", "u_color", "u_sf", "u_phase", "u_contrast",
                                             "u_texmap") if k in self.prog}
        if "u_tex" in self.prog:
            self.prog["u_tex"].value = 0
        self.set_geometry(geom)

    def set_geometry(self, geom: Geometry):
        self.geom = geom
        g = Geometry.from_dict(geom.to_dict())
        g.width_px, g.height_px = self.size          # the real framebuffer decides pixels
        self.g = g
        self._ppd = g.ppd
        self._deg_space = 2 if g.mode == "spherical" else 1
        self._set("u_res", self.size)
        self._set("u_ppd", self._ppd)
        self._set("u_eye", g.eye_px())
        self.pd = g.pd_px()

    def _set(self, k, v):
        u = self._u.get(k)
        if u is not None:
            u.value = v

    def _space(self, s):
        if s == "pix":
            return 0
        if s == "norm":
            return 3
        return self._deg_space

    def _slots(self, name, img, smooth):
        """Two textures per image stack (ping-pong), so the next frame can be uploaded while this one shows."""
        h, w = img.shape[:2]
        u8 = img.dtype == np.uint8
        rec = self.textures.get(name)
        if rec is None or rec["shape"] != (h, w) or rec["u8"] != u8:
            if rec is not None:
                for t in rec["tex"]:
                    t.release()
            texs = []
            for _ in range(2):
                t = self.ctx.texture((w, h), 1, dtype="f1" if u8 else "f4")
                t.repeat_x = t.repeat_y = False
                texs.append(t)
            rec = {"tex": texs, "idx": [None, None], "shape": (h, w), "u8": u8, "smooth": None, "cur": 0}
            self.textures[name] = rec
        if rec["smooth"] != smooth:
            f = self.mgl.LINEAR if smooth else self.mgl.NEAREST
            for t in rec["tex"]:
                t.filter = (f, f)
            rec["smooth"] = smooth
        return rec

    @staticmethod
    def _upload(rec, slot, img, index):
        data = np.ascontiguousarray(img, dtype=np.uint8 if rec["u8"] else np.float32)
        rec["tex"][slot].write(data.tobytes())
        rec["idx"][slot] = index

    def _texture(self, prim):
        rec = self._slots(prim.tex, prim.image, prim.smooth)
        if prim.tex_index in rec["idx"]:
            slot = rec["idx"].index(prim.tex_index)
        else:                                   # not uploaded in advance: upload now (may cost this frame)
            slot = 1 - rec["cur"]
            self._upload(rec, slot, prim.image, prim.tex_index)
        rec["cur"] = slot
        self._set("u_texmap", (2.0, -1.0) if rec["u8"] else (1.0, 0.0))
        return rec["tex"][slot]

    def prefetch(self, frame):
        """Upload images marked as coming next into the texture slot that is not on screen."""
        for pr in frame.prims:
            if pr.kind != "image" or pr.next_image is None:
                continue
            rec = self._slots(pr.tex, pr.image, pr.smooth)
            if pr.next_index not in rec["idx"]:
                self._upload(rec, 1 - rec["cur"], pr.next_image, pr.next_index)

    def draw_prim(self, pr):
        kind = KINDS[pr.kind]
        self._set("u_kind", kind)
        if kind:
            space = self._space(pr.space)
            self._set("u_space", space)
            x, y, w, h = pr.x, pr.y, pr.w, pr.h
            self._set("u_center", (float(x), float(y)))
            self._set("u_size", (float(max(w, 1e-6)), float(max(h, 1e-6))))
            self._set("u_ori", float(pr.ori))
            if kind == 3:
                self._set("u_sf", float(pr.sf))
                self._set("u_phase", float(pr.phase))
                self._set("u_contrast", float(pr.contrast))
            elif kind == 4:
                self._texture(pr).use(0)
        self._set("u_color", tuple(float(c) for c in pr.color))
        self.vao.render(self.mgl.TRIANGLES, vertices=3)

    def draw(self, frame):
        self.ctx.clear(0.5, 0.5, 0.5, 1.0)
        for pr in frame.prims:
            self.draw_prim(pr)
        if frame.pd is not None:
            self.draw_pd(bool(frame.pd))
        self.prefetch(frame)

    def draw_pd(self, on):
        from .stimuli.base import Prim
        x, y, d = self.pd
        c = 1.0 if on else -1.0
        self.draw_prim(Prim("ellipse", x, y, d, d, 0.0, (c, c, c), space="pix"))

    def release(self):
        for rec in self.textures.values():
            for t in rec["tex"]:
                try:
                    t.release()
                except Exception:
                    pass
        self.textures.clear()


# ---------------------------------------------------------------------- numpy reference (self-test)
def reference_image(frame, geom: Geometry, size):
    """The same image computed with numpy, for checking the shader (uint8 RGB, row 0 = top)."""
    W, H = size
    g = Geometry.from_dict(geom.to_dict())
    g.width_px, g.height_px = W, H
    xs = np.arange(W) + 0.5 - 0.5 * W
    ys = (np.arange(H)[::-1] + 0.5) - 0.5 * H          # row 0 at the top -> y up
    X, Y = np.meshgrid(xs, ys)
    img = np.zeros((H, W, 3))
    prims = list(frame.prims)
    if frame.pd is not None:
        from .stimuli.base import Prim
        x, y, d = g.pd_px()
        c = 1.0 if frame.pd else -1.0
        prims.append(Prim("ellipse", x, y, d, d, 0, (c, c, c), space="pix"))
    ex, ey, ed = g.eye_px()
    for pr in prims:
        col = np.array(pr.color, float)
        if pr.kind == "fill":
            img[:] = col
            continue
        if pr.space == "pix":
            PX, PY = X, Y
        elif pr.space == "norm":
            PX, PY = X / (0.5 * W), Y / (0.5 * H)
        elif g.mode == "linear":
            PX, PY = X / g.ppd, Y / g.ppd
        else:
            vx, vy, vz = X - ex, Y - ey, np.full_like(X, ed)
            n = np.sqrt(vx ** 2 + vy ** 2 + vz ** 2)
            PX, PY = np.degrees(np.arctan2(vx, vz)), np.degrees(np.arcsin(vy / n))
            if pr.kind == "ellipse" and abs(pr.w - pr.h) < 1e-4:
                az, el = math.radians(pr.x), math.radians(pr.y)
                c = np.array([math.cos(el) * math.sin(az), math.sin(el), math.cos(el) * math.cos(az)])
                ang = np.degrees(np.arccos(np.clip((vx * c[0] + vy * c[1] + vz * c[2]) / n, -1, 1)))
                img[ang <= pr.w / 2] = col
                continue
        th = math.radians(pr.ori)
        dx, dy = PX - pr.x, PY - pr.y
        lx = math.cos(th) * dx - math.sin(th) * dy
        ly = math.sin(th) * dx + math.cos(th) * dy
        if pr.kind == "ellipse":
            m = (lx / (pr.w / 2)) ** 2 + (ly / (pr.h / 2)) ** 2 <= 1
        else:
            m = (np.abs(lx) <= pr.w / 2) & (np.abs(ly) <= pr.h / 2)
        if pr.kind == "grating":
            v = pr.contrast * np.sin(2 * np.pi * (lx * pr.sf - pr.phase))
            img[m] = (v[..., None] * col)[m]
        elif pr.kind == "image":
            a = np.asarray(pr.image, float)
            if np.asarray(pr.image).dtype == np.uint8:
                a = a / 127.5 - 1.0
            ih, iw = a.shape
            u = np.clip(((lx / pr.w + 0.5) * iw).astype(int), 0, iw - 1)
            vv = np.clip(((0.5 - ly / pr.h) * ih).astype(int), 0, ih - 1)     # nearest sampling
            img[m] = (a[vv, u][..., None] * col)[m]
        else:
            img[m] = col
    return np.clip(np.round((img + 1) * 0.5 * 255), 0, 255).astype(np.uint8)


def offscreen(frames, geom: Geometry, size=(400, 225)):
    """Render frames into an offscreen framebuffer with a headless context (EGL / standalone).
    Returns a list of uint8 RGB images (row 0 = top), or raises if no OpenGL is available."""
    import moderngl
    try:
        ctx = moderngl.create_standalone_context(require=330)
    except Exception:
        ctx = moderngl.create_standalone_context(require=330, backend="egl")
    try:
        fbo = ctx.simple_framebuffer(size, components=4)
        fbo.use()
        r = Renderer(ctx, size, geom)
        out = []
        for fr in frames:
            r.draw(fr)
            data = np.frombuffer(fbo.read(components=3, alignment=1), np.uint8).reshape(size[1], size[0], 3)
            out.append(data[::-1].copy())
        renderer = ctx.info.get("GL_RENDERER", "?")
        r.release()
        return out, renderer
    finally:
        ctx.release()
