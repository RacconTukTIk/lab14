"""Interactive OpenGL 3.3 lighting lab."""
import argparse
from ctypes import c_void_p
from math import sin, cos, radians, tan
from pathlib import Path

import numpy as np
import pygame as pg
from OpenGL import GL as gl
from OpenGL.GL.shaders import compileProgram, compileShader

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / 'assets'
MODELS = ('Phong', 'Toon', 'Cook–Torrance')
# Russian display name and initial shader for each OBJ group.
OBJECTS = {
    'Table': ('Стол', 2), 'Vase': ('Ваза', 0), 'Bouquet': ('Тюльпаны', 1),
    'Atlas': ('Атлас', 2), 'Diary': ('Блокнот', 1), 'Mug': ('Чашка', 0),
    'Orange': ('Апельсин', 2), 'Mandarin': ('Мандарин', 1)
}


def read_obj(path):
    positions, coords, normals = [], [], []
    groups = {}
    name = material = None
    for number, line in enumerate(path.read_text().splitlines(), 1):
        fields = line.partition('#')[0].split()
        if not fields:
            continue
        tag, *args = fields
        if tag == 'o':
            name = args[0]
        elif tag == 'usemtl':
            material = args[0]
        elif tag == 'v':
            positions.append(tuple(map(float, args[:3])))
        elif tag == 'vt':
            coords.append(tuple(map(float, args[:2])))
        elif tag == 'vn':
            normal = tuple(map(float, args))
            if not np.isfinite(normal).all() or np.linalg.norm(normal) < 1e-6:
                raise ValueError(f'{path}:{number} invalid normal')
            normals.append(normal)
        elif tag == 'f':
            face = []
            for ref in args:
                i, j, k = map(int, ref.split('/'))
                face.append(positions[i-1] + coords[j-1] + normals[k-1])
            vertices = groups.setdefault((name, material), [])
            for i in range(1, len(face)-1):
                vertices.extend((face[0], face[i], face[i+1]))
    return groups


def program(vertex, fragment):
    return compileProgram(compileShader(vertex, gl.GL_VERTEX_SHADER),
                          compileShader(fragment, gl.GL_FRAGMENT_SHADER))


def upload(surface, srgb=False):
    tex = gl.glGenTextures(1)
    gl.glBindTexture(gl.GL_TEXTURE_2D, tex)
    gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_SRGB8 if srgb else gl.GL_RGB8,
                    *surface.get_size(), 0, gl.GL_RGB, gl.GL_UNSIGNED_BYTE,
                    pg.image.tobytes(surface, 'RGB', True))
    if srgb:
        gl.glGenerateMipmap(gl.GL_TEXTURE_2D)
    gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER,
                       gl.GL_LINEAR_MIPMAP_LINEAR if srgb else gl.GL_LINEAR)
    return tex


def direction(azimuth, elevation):
    a, e = radians(azimuth), radians(elevation)
    return np.array([sin(a)*cos(e), sin(e), cos(a)*cos(e)])


def camera(angle, elevation, distance, aspect):
    back = direction(angle, elevation)
    eye = np.array([0, 1.94, 0]) + distance*back
    right = direction(angle+90, 0)
    view = np.eye(4)
    view[:3, :3] = [right, np.cross(back, right), back]
    view[:3, 3] = -view[:3, :3] @ eye
    f = min(1., aspect)/tan(radians(18))
    projection = np.array([[f/aspect, 0, 0, 0], [0, f, 0, 0],
                           [0, 0, -1.004, -.2004], [0, 0, -1, 0]])
    return eye, np.asarray(projection @ view, dtype='f')


class Renderer:
    def __init__(self):
        self.vao = gl.glGenVertexArrays(1)
        gl.glBindVertexArray(self.vao)
        gl.glPixelStorei(gl.GL_UNPACK_ALIGNMENT, 1)
        gl.glPixelStorei(gl.GL_PACK_ALIGNMENT, 1)
        self.shader = program((ROOT/'scene.vert').read_text(), (ROOT/'scene.frag').read_text())
        self.ui = program("""#version 330 core
            out vec2 uv;
            void main(){
                uv=vec2((gl_VertexID<<1)&2,gl_VertexID&2);
                gl_Position=vec4(2.*uv-1.,0,1);
            }""", """#version 330 core
            in vec2 uv;
            out vec4 color;
            uniform sampler2D panel;
            uniform float split;
            void main(){
                float glow=exp(-4.*dot(uv-vec2(.36,.55),uv-vec2(.36,.55)));
                color=uv.x<split ? vec4(vec3(.033,.057,.087)+glow*vec3(.13,.225,.23),1.)
                    : texture(panel,vec2((uv.x-split)/(1.-split),uv.y));
            }""")
        self.textures, self.batches = {}, []
        data = []
        for (obj, mat), rows in read_obj(ASSETS/'scene.obj').items():
            if mat not in self.textures:
                self.textures[mat] = upload(pg.image.load(ASSETS/(mat+'.png')), True)
            self.batches.append((obj, mat, len(data), len(rows)))
            data.extend(rows)
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, gl.glGenBuffers(1))
        gl.glBufferData(gl.GL_ARRAY_BUFFER, np.array(data, 'f'), gl.GL_STATIC_DRAW)
        for i, (size, offset) in enumerate(((3, 0), (2, 12), (3, 20))):
            gl.glEnableVertexAttribArray(i)
            gl.glVertexAttribPointer(i, size, gl.GL_FLOAT, False, 32, c_void_p(offset))
        self.panel = None

    def draw(self, state, width, height):
        scene_w = width-state.width
        gl.glViewport(0, 0, width, height)
        gl.glClear(gl.GL_DEPTH_BUFFER_BIT)
        gl.glDisable(gl.GL_DEPTH_TEST)
        gl.glUseProgram(self.ui)
        if state.dirty:
            if self.panel is not None:
                gl.glDeleteTextures([self.panel])
            self.panel = upload(state.paint())
        gl.glBindTexture(gl.GL_TEXTURE_2D, self.panel)
        gl.glUniform1f(gl.glGetUniformLocation(self.ui, 'split'), scene_w/width)
        gl.glDrawArrays(gl.GL_TRIANGLES, 0, 3)

        gl.glViewport(0, 0, scene_w, height)
        gl.glEnable(gl.GL_DEPTH_TEST)
        gl.glUseProgram(self.shader)
        loc = lambda key: gl.glGetUniformLocation(self.shader, key)
        eye, vp = camera(*state.orbit, scene_w/height)
        gl.glUniformMatrix4fv(loc('vp'), 1, True, vp)
        gl.glUniform3f(loc('eye'), *eye)
        point, sun, spot = state.values
        gl.glUniform3f(loc('pointPos'), *point[1:])
        gl.glUniform3f(loc('sunDir'), *direction(*sun[1:]))
        gl.glUniform3f(loc('spotPos'), *spot[1:4])
        gl.glUniform3f(loc('spotDir'), *direction(*spot[4:6]))
        gl.glUniform1f(loc('cone'), radians(spot[6]/2))
        gl.glUniform3f(loc('power'), *(v[0]*on for v, on in zip(state.values, state.enabled)))
        for obj, mat, start, count in self.batches:
            gl.glUniform1i(loc('model'), state.models[obj])
            gl.glUniform1i(loc('tabletop'), int(obj == 'Table'))
            gl.glBindTexture(gl.GL_TEXTURE_2D, self.textures[mat])
            gl.glDrawArrays(gl.GL_TRIANGLES, start, count)


POS = [('Положение '+axis, -6, 6) for axis in 'XYZ']
DIR = [('Азимут °', -180, 180), ('Наклон °', -90, 90)]
PARAMS = [
    [('Интенсивность', 0, 60), *POS],
    [('Интенсивность', 0, 3), *DIR],
    [('Интенсивность', 0, 120), *POS, *DIR, ('Угол конуса °', 5, 150)]
]
ACCENT = (99, 222, 197)
WHITE = (234, 240, 246)
DIM = (160, 179, 196)


class Controls:
    width = 332
    height = 744

    def __init__(self):
        self.orbit = [9, 21, 10.2]
        self.values = [[14, -3, 3.6, 2], [.82, -135, -48], [35, 2, 5, 2, -150, -54, 49]]
        self.enabled = [True]*3
        self.models = {k: v[1] for k, v in OBJECTS.items()}
        self.tab = 0
        self.drag = None
        self.dirty = True
        self.fonts = {s: pg.font.SysFont('arial,dejavusans', s, bold=s in (14, 24))
                      for s in (14, 16, 18, 24)}

    def paint(self):
        surf = pg.Surface((self.width, self.height))
        surf.fill('#131d2a')

        def label(x, y, value, color=WHITE, size=16, anchor='midleft'):
            img = self.fonts[size].render(value, True, color)
            surf.blit(img, img.get_rect(**{anchor: (x, y)}))

        label(20, 28, 'Освещение', WHITE, 24)
        label(311, 29, 'ЛР   /   14', ACCENT, 14, 'midright')
        for i, title in enumerate(('Точка', 'Солнце', 'Прожектор')):
            active = i == self.tab
            pg.draw.rect(surf, ACCENT if active else '#253346', (20+i*99, 56, 94, 34), border_radius=7)
            label(67+i*99, 73, title, '#10232c' if active else WHITE, 16, 'center')
        on = self.enabled[self.tab]
        label(20, 114, 'Источник включён' if on else 'Источник выключен')
        pg.draw.rect(surf, ACCENT if on else '#435366', (270, 103, 42, 22), border_radius=11)
        pg.draw.circle(surf, '#131d2a', (301 if on else 281, 114), 8)
        for i, (name, low, high) in enumerate(PARAMS[self.tab]):
            value = self.values[self.tab][i]
            y = 164+i*38
            label(20, y-16, name, DIM)
            label(312, y-16, f'{value:.2f}', WHITE, 16, 'midright')
            x = round(20+292*(value-low)/(high-low))
            pg.draw.line(surf, '#3c4c5f', (20,y), (312,y), 3)
            pg.draw.line(surf, ACCENT, (20,y), (x,y), 3)
            pg.draw.circle(surf, ACCENT, (x,y), 5)
        pg.draw.line(surf, '#344458', (20,410), (312,410))
        label(20, 434, 'Модели освещения', WHITE, 18)
        label(312, 435, 'сменить', DIM, 14, 'midright')
        for i, (key, model) in enumerate(self.models.items()):
            y = 466+26*i
            label(20, y, OBJECTS[key][0])
            label(312, y, MODELS[model], (ACCENT, '#ffc17c', '#b5aeff')[model], 16, 'midright')
        pg.draw.line(surf, '#344458', (20,673), (312,673))
        label(20, 695, 'ЛКМ — вращение   ·   Колесо — масштаб', DIM, 14)
        label(20, 719, '1 / 2 / 3 — свет     R — сброс     Esc — выход', DIM, 14)
        self.dirty = False
        return surf

    def mouse(self, event, w, h):
        x, y = event.pos
        x -= w-self.width
        y *= self.height/h
        if event.type == pg.MOUSEBUTTONDOWN:
            self.dirty = True
            if x < 0:
                self.drag = 'camera'
            elif 56 <= y <= 90 and 20 <= x < 315:
                self.tab = (x-20)//99
            elif 98 <= y <= 130:
                self.enabled[self.tab] ^= True
            elif 453 <= y < 661:
                key = list(self.models)[int((y-453)//26)]
                self.models[key] = (self.models[key]+1)%3
            else:
                i = round((y-164)/38)
                if 0 <= i < len(PARAMS[self.tab]) and abs(y-164-38*i)<11:
                    self.drag = i
        if self.drag == 'camera' and event.type == pg.MOUSEMOTION:
            self.orbit[0] -= .4*event.rel[0]
            self.orbit[1] = np.clip(self.orbit[1]+.35*event.rel[1], 4, 83)
        elif isinstance(self.drag, int):
            _, low, high = PARAMS[self.tab][self.drag]
            self.values[self.tab][self.drag] = low+(high-low)*np.clip((x-20)/292, 0, 1)
            self.dirty = True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--preview', type=Path, help='Render one frame to PNG and exit')
    args = parser.parse_args()
    pg.display.init()
    pg.font.init()
    pg.display.gl_set_attribute(pg.GL_CONTEXT_MAJOR_VERSION, 3)
    pg.display.gl_set_attribute(pg.GL_CONTEXT_MINOR_VERSION, 3)
    pg.display.gl_set_attribute(pg.GL_CONTEXT_PROFILE_MASK, pg.GL_CONTEXT_PROFILE_CORE)
    pg.display.gl_set_attribute(pg.GL_DEPTH_SIZE, 24)
    desktop = pg.display.get_desktop_sizes()[0]
    w, h = (1280, 744) if args.preview else (min(1280, desktop[0]-60), min(744, desktop[1]-100))
    flags = pg.OPENGL | pg.DOUBLEBUF | (pg.HIDDEN if args.preview else pg.RESIZABLE)
    pg.display.gl_set_attribute(pg.GL_MULTISAMPLEBUFFERS, 1)
    pg.display.gl_set_attribute(pg.GL_MULTISAMPLESAMPLES, 4)
    try:
        pg.display.set_mode((w, h), flags)
    except pg.error:
        pg.display.gl_set_attribute(pg.GL_MULTISAMPLEBUFFERS, 0)
        pg.display.gl_set_attribute(pg.GL_MULTISAMPLESAMPLES, 0)
        pg.display.set_mode((w, h), flags)
    pg.display.set_caption('Лабораторная работа № 14  |  Освещение')
    renderer = Renderer()
    state = Controls()
    clock = pg.time.Clock()
    while True:
        w, h = pg.display.get_window_size()
        for event in pg.event.get():
            if event.type == pg.QUIT:
                return
            if event.type == pg.KEYDOWN:
                if event.key == pg.K_ESCAPE:
                    return
                if event.key == pg.K_r:
                    state = Controls()
                if pg.K_1 <= event.key <= pg.K_3:
                    state.tab = event.key-pg.K_1
                    state.drag = None
                    state.dirty = True
            if event.type == pg.MOUSEWHEEL:
                state.orbit[2] = np.clip(state.orbit[2]-.45*event.y, 4, 22)
            if event.type == pg.MOUSEBUTTONUP and event.button == 1:
                state.drag = None
            if (event.type == pg.MOUSEBUTTONDOWN and event.button == 1 or
                    event.type == pg.MOUSEMOTION and state.drag is not None):
                state.mouse(event, w, h)
        if w > state.width and h > 0:
            renderer.draw(state, w, h)
            if args.preview:
                data = gl.glReadPixels(0, 0, w, h, gl.GL_RGB, gl.GL_UNSIGNED_BYTE)
                pg.image.save(pg.image.frombytes(data, (w,h), 'RGB', True), args.preview)
                return
            pg.display.flip()
        clock.tick(60)


if __name__ == '__main__':
    try:
        main()
    finally:
        pg.quit()

