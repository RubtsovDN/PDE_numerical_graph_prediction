"""Периодические спектральные операторы. Поле: (..., Nx, Ny, 2)."""
import numpy as np

class PeriodicOperators:
    def __init__(self, x1, x2):
        self.x1, self.x2 = np.asarray(x1), np.asarray(x2)
        nx, ny = len(x1), len(x2)
        self.kx = (2*np.pi*np.fft.fftfreq(nx, x1[1]-x1[0]))[:, None]
        self.ky = (2*np.pi*np.fft.fftfreq(ny, x2[1]-x2[0]))[None, :]
        ix, iy = np.fft.fftfreq(nx)*nx, np.fft.fftfreq(ny)*ny
        self.keep = (np.abs(ix[:, None]) < nx/4) & (np.abs(iy[None, :]) < ny/4)
        self.kmax = max(float(np.max(np.abs(self.kx[self.keep.any(axis=1)]))),
                        float(np.max(np.abs(self.ky[:, self.keep.any(axis=0)]))))

    def dx(self, a, axis):
        wave = self.kx if axis == 0 else self.ky
        return np.fft.ifft2(1j*wave*np.fft.fft2(a, axes=(-2, -1)), axes=(-2, -1)).real

    def grad(self, scalar):
        return np.stack((self.dx(scalar, 0), self.dx(scalar, 1)), axis=-1)

    def div(self, vector):
        return self.dx(vector[..., 0], 0) + self.dx(vector[..., 1], 1)

    def curl(self, vector):
        return self.dx(vector[..., 1], 0) - self.dx(vector[..., 0], 1)

    def rot(self, scalar):
        return np.stack((self.dx(scalar, 1), -self.dx(scalar, 0)), axis=-1)

    def laplacian(self, vector):
        f = np.fft.fft2(vector, axes=(-3, -2))
        return np.fft.ifft2(-(self.kx**2+self.ky**2)[..., None]*f, axes=(-3, -2)).real

    def project(self, vector):
        f = np.fft.fft2(vector, axes=(-3, -2))
        return np.fft.ifft2(f*self.keep[..., None], axes=(-3, -2)).real

    def project_terms(self, terms):
        f = np.fft.fft2(terms, axes=(-4, -3))
        return np.fft.ifft2(f*self.keep[..., None, None], axes=(-4, -3)).real

def operator_fields(U, ops):
    """Восемь векторных каналов, форма (..., Nx, Ny, 2, 8)."""
    u, v = U[..., 0], U[..., 1]
    ux, uy, vx, vy = ops.dx(u, 0), ops.dx(u, 1), ops.dx(v, 0), ops.dx(v, 1)
    L = ops.grad(ux+vy)
    T = ops.laplacian(U)-L  # Тождественно −rot(curl U); знак проверяется тестом.
    A = -np.stack((ux+uy, vx+vy), axis=-1)/np.sqrt(2)
    norm2 = u*u+v*v
    Q = np.stack((-v, u), axis=-1)
    G = -ops.grad(norm2/2)
    V = -(vx-uy)[..., None]*Q
    C = -norm2[..., None]*U
    return ops.project_terms(np.stack((L, T, A, G, V, U, C, Q), axis=-1))
