"""Run a rendering smoke test in a hidden OpenGL window."""
import numpy as np
import pygame as pg
from OpenGL import GL as gl
from main import Controls, Renderer, PARAMS, OBJECTS


def check():
    pg.display.init()
    pg.font.init()
    pg.display.set_mode((1000, 744), pg.OPENGL | pg.HIDDEN)
    renderer = Renderer()
    state = Controls()
    width = 1000-state.width

    def frame():
        state.dirty = True
        renderer.draw(state, 1000, 744)
        data = gl.glReadPixels(0, 0, width, 744, gl.GL_RGB, gl.GL_UNSIGNED_BYTE)
        return np.frombuffer(data, np.uint8).astype(int)

    def click(x, y):
        event = pg.event.Event(pg.MOUSEBUTTONDOWN, pos=(width+x, y))
        state.mouse(event, 1000, 744)
        state.drag = None

    state.enabled = [False]*3
    base = frame()
    for i, params in enumerate(PARAMS):
        click(60+99*i, 73)
        state.enabled = [j == i for j in range(3)]
        lit = frame()
        assert np.mean(abs(lit-base)) > 1, i
        for j, (name, _, _) in enumerate(params):
            old = state.values[i][j]
            click(55, 164+38*j)
            assert np.any(frame() != lit), (i, name)
            state.values[i][j] = old

    state.enabled = [True]*3
    for i, name in enumerate(OBJECTS):
        before = frame()
        click(152, 466+26*i)
        assert np.any(frame() != before), name
    print('OK: 3 lights, 14 sliders, 8 objects')


if __name__ == '__main__':
    try:
        check()
    finally:
        pg.quit()
