# Standard library
import math
import os
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Optional, Tuple
import re 

# Third-party
import numpy as np
import spiceypy as spice
from numba import njit
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field
from pydantic import BaseModel, Field, field_validator

# Local
from leo_gym.orbit.dynamics.propagators import PropagatorModels

np.seterr(invalid='ignore')

@lru_cache(maxsize=200_000)
def _spkpos_cached(body: str, et: float) -> NDArray:
    pos, _ = spice.spkpos(body, et, 'J2000', 'NONE', 'Earth')
    pos = pos*10**3
    pos.flags.writeable = False
    return pos

@lru_cache(maxsize=200_000)
def _DCM_eci2ecef_cached(et: float) -> NDArray:
    DCM = spice.sxform('J2000', 'ITRF93', et)[:3, :3]
    DCM.flags.writeable = False
    return DCM

def _norm(x: NDArray) -> float:
    x = x.ravel()
    return math.sqrt(x.dot(x))

# ===== Numba compiled force model =====
# p = [flag_rtn_thrust, flag_mass_loss, flag_pert_moon, flag_pert_sun, flag_pert_srp,
#      flag_pert_drag, flag_pert_irr_grav, m, f_max, g0, Isp, Ad, Cd, Cr, As,
#      GM_Earth, GM_Moon, GM_Sun, R_Earth, R_Sun, omega_Earth, P, AU]

_PEDM_H0 = np.array([0, 25, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 180, 200,
                     250, 300, 350, 400, 450, 500, 600, 700, 800, 900, 1000], dtype=np.float64)
_PEDM_RHO0 = np.array([1.225, 3.899e-2, 1.774e-2, 3.972e-3, 1.057e-3, 3.206e-4, 8.770e-5, 1.905e-5,
                       3.396e-6, 5.297e-7, 9.661e-8, 2.438e-8, 8.484e-9, 3.845e-9, 2.070e-9, 5.464e-10,
                       2.789e-10, 7.248e-11, 2.418e-11, 9.518e-12, 3.725e-12, 1.585e-12, 6.967e-13,
                       1.454e-13, 3.614e-14, 1.170e-14, 5.245e-15, 3.019e-15])
_PEDM_H = np.array([7.249, 6.349, 6.682, 7.554, 8.382, 7.714, 6.549, 5.799, 5.382, 5.877, 7.263, 9.473,
                    12.636, 16.149, 22.523, 29.740, 37.105, 45.546, 53.628, 53.298, 58.515, 60.828,
                    63.822, 71.835, 88.667, 124.64, 181.05, 268.00])

@njit(cache=True)
def _norm3(x):
    return math.sqrt(x[0]*x[0] + x[1]*x[1] + x[2]*x[2])

@njit(cache=True)
def _legendre_jit(n_max, m_max, latgc):
    pnm = np.zeros((n_max + 1, m_max + 1))
    dpnm = np.zeros((n_max + 1, m_max + 1))

    pnm[0, 0] = 1.0
    cos_fi = math.cos(latgc)
    sin_fi = math.sin(latgc)

    pnm[1, 1] = math.sqrt(3) * cos_fi
    dpnm[1, 1] = -math.sqrt(3) * sin_fi

    for i in range(2, n_max + 1):
        pnm[i, i] = math.sqrt((2 * i + 1) / (2 * i)) * cos_fi * pnm[i - 1, i - 1]
        dpnm[i, i] = math.sqrt((2 * i + 1) / (2 * i)) * (
                    (cos_fi * dpnm[i - 1, i - 1]) - (sin_fi * pnm[i - 1, i - 1]))

    for i in range(1, n_max + 1):
        pnm[i, i - 1] = math.sqrt(2 * i + 1) * sin_fi * pnm[i - 1, i - 1]
        dpnm[i, i - 1] = (math.sqrt(2 * i + 1) *
                          ((cos_fi * pnm[i - 1, i - 1]) + (sin_fi * dpnm[i - 1, i - 1])))

    for j in range(m_max + 1):
        for i in range(j + 2, n_max + 1):
            pnm[i, j] = math.sqrt((2 * i + 1) / ((i - j) * (i + j))) * (
                        (math.sqrt(2 * i - 1) * sin_fi * pnm[i - 1, j]) - (
                            math.sqrt(((i + j - 1) * (i - j - 1)) / (2 * i - 3)) * pnm[i - 2, j]))
            dpnm[i, j] = math.sqrt((2 * i + 1) / ((i - j) * (i + j))) * (
                        (math.sqrt(2 * i - 1) * sin_fi * dpnm[i - 1, j]) + (
                            math.sqrt(2 * i - 1) * cos_fi * pnm[i - 1, j]) - (
                                    math.sqrt(((i + j - 1) * (i - j - 1)) / (2 * i - 3)) * dpnm[i - 2, j]))
    return pnm, dpnm

@njit(cache=True)
def _irregular_grav_jit(r, E, Cnm, Snm, n_max, m_max, GM, R):
    r_bf = np.zeros(3)
    for i in range(3):
        r_bf[i] = E[i, 0]*r[0] + E[i, 1]*r[1] + E[i, 2]*r[2]

    d = _norm3(r_bf)
    latgc = math.asin(r_bf[2] / d)
    lon = math.atan2(r_bf[1], r_bf[0])

    pnm, dpnm = _legendre_jit(n_max, m_max, latgc)

    dUdr = 0.0
    dUdlatgc = 0.0
    dUdlon = 0.0
    for n in range(n_max + 1):
        b1 = (-GM / d ** 2) * (R / d) ** n * (n + 1)
        b2 = (GM / d) * (R / d) ** n
        q1 = q2 = q3 = 0.0
        for m in range(m_max + 1):
            cos_ml = math.cos(m * lon)
            sin_ml = math.sin(m * lon)
            cs = Cnm[n, m] * cos_ml + Snm[n, m] * sin_ml
            q1 += pnm[n, m] * cs
            q2 += dpnm[n, m] * cs
            q3 += m * pnm[n, m] * (Snm[n, m] * cos_ml - Cnm[n, m] * sin_ml)
        dUdr += q1 * b1
        dUdlatgc += q2 * b2
        dUdlon += q3 * b2

    x, y, z = r_bf[0], r_bf[1], r_bf[2]
    r2xy = x ** 2 + y ** 2
    sqrt_r2xy = math.sqrt(r2xy)

    ax = (1 / d * dUdr - z / (d ** 2 * sqrt_r2xy) * dUdlatgc) * x - (1 / r2xy * dUdlon) * y
    ay = (1 / d * dUdr - z / (d ** 2 * sqrt_r2xy) * dUdlatgc) * y + (1 / r2xy * dUdlon) * x
    az = 1 / d * dUdr * z + sqrt_r2xy / (d ** 2) * dUdlatgc

    a = np.zeros(3)
    for i in range(3):
        a[i] = E[0, i]*ax + E[1, i]*ay + E[2, i]*az
    return a

@njit(cache=True)
def _dcm_eci2rtn_jit(r, v):
    r_n = r / _norm3(r)
    v_n = v / _norm3(v)
    h = np.array([
        r_n[1]*v_n[2] - r_n[2]*v_n[1],
        r_n[2]*v_n[0] - r_n[0]*v_n[2],
        r_n[0]*v_n[1] - r_n[1]*v_n[0],
    ])
    h_n = h / _norm3(h)
    t_n = np.array([
        h_n[1]*r_n[2] - h_n[2]*r_n[1],
        h_n[2]*r_n[0] - h_n[0]*r_n[2],
        h_n[0]*r_n[1] - h_n[1]*r_n[0],
    ])
    DCM = np.empty((3, 3))
    DCM[0, :] = r_n
    DCM[1, :] = t_n
    DCM[2, :] = h_n
    return DCM

@njit(cache=True)
def _a_thruster_jit(r, v, u, p):
    m = p[7]
    a_eci = np.zeros(3)
    if m <= 0:
        return a_eci
    if p[0]:
        if not (u[0] != 0 or u[1] != 0 or u[2] != 0):
            return a_eci
        DCM = _dcm_eci2rtn_jit(r, v)
        a_rtn = u / m
    else:
        DCM = _dcm_eci2rtn_jit(r, v)
        a_in = u / m
        a_rtn = DCM @ a_in
        for i in range(3):
            a_rtn[i] = min(max(a_rtn[i], -p[8] / m), p[8] / m)
    for i in range(3):
        a_eci[i] = DCM[0, i]*a_rtn[0] + DCM[1, i]*a_rtn[1] + DCM[2, i]*a_rtn[2]
    return a_eci

@njit(cache=True)
def _third_body_jit(r, r_b, GM):
    d = r_b - r
    return GM * (d / _norm3(d) ** 3 - r_b / _norm3(r_b) ** 3)

@njit(cache=True)
def _a_srp_jit(r, r_sun, p):
    s = r
    d = r_sun - s
    d_norm = _norm3(d)
    s_norm = _norm3(s)

    a = np.arcsin(p[19] / d_norm)
    b = np.arcsin(p[18] / s_norm)
    c = np.arccos((-s[0]*d[0] - s[1]*d[1] - s[2]*d[2]) / (s_norm * d_norm))

    if c >= a + b:
        nu = 1.0
    elif abs(a - b) < c < a + b:
        X = (c**2 + a**2 - b**2) / (2 * c)
        Y = np.sqrt(a**2 - X**2)
        A = (
            a**2 * np.arccos(X / a)
            + b**2 * np.arccos((c - X) / b)
            - c * Y
        )
        nu = 1 - A / (np.pi * a**2)
    elif c < b - a and b > a:
        nu = 0.0
    elif c < a - b and a > b:
        nu = 1 - (b**2 / a**2)
    else:
        nu = 0.0

    sr = s - r_sun
    return nu * p[21] * p[22]**2 * p[13] * p[14] / p[7] * sr / _norm3(sr)**3

@njit(cache=True)
def _a_drag_jit(r, v, p):
    h = (_norm3(r) - p[18]) / 1000
    k = _PEDM_H0.shape[0] - 1
    if h >= 0:
        for i in range(_PEDM_H0.shape[0]):
            if h >= _PEDM_H0[i]:
                k = i
    rho = _PEDM_RHO0[k] * np.exp(-(h - _PEDM_H0[k]) / _PEDM_H[k])

    w = p[20]
    v_rel = v - np.array([-w * r[1], w * r[0], 0.0])
    v_rel_norm = _norm3(v_rel)
    return - 1 / 2 * ((p[11] * p[12]) / p[7]) * rho * v_rel_norm**2 * (v_rel / v_rel_norm)

@njit(cache=True)
def _dxdt_jit(x, u, p, r_moon, r_sun, E, Cnm, Snm):
    r = x[:3]
    v = x[3:6]

    if p[6]:
        gravity = _irregular_grav_jit(r, E, Cnm, Snm, 2, 2, p[15], p[18])
    else:
        gravity = (-p[15] / (_norm3(r) ** 3)) * r

    thrust = _a_thruster_jit(r, v, u, p)

    acc = gravity + thrust
    if p[2]:
        acc = acc + _third_body_jit(r, r_moon, p[16])
    if p[3]:
        acc = acc + _third_body_jit(r, r_sun, p[17])
    if p[4]:
        acc = acc + _a_srp_jit(r, r_sun, p)
    if p[5]:
        acc = acc + _a_drag_jit(r, v, p)

    out = np.empty(7)
    out[:3] = v
    out[3:6] = acc
    out[6] = -_norm3(thrust * p[7]) / (p[9] * p[10]) if p[1] else 0.0
    return out

@njit(cache=True)
def _rk4_jit(x, u, dt, p, r_moon, r_sun, E, Cnm, Snm):
    k1 = dt * _dxdt_jit(x, u, p, r_moon, r_sun, E, Cnm, Snm)
    k2 = dt * _dxdt_jit(x + 0.5 * k1, u, p, r_moon, r_sun, E, Cnm, Snm)
    k3 = dt * _dxdt_jit(x + 0.5 * k2, u, p, r_moon, r_sun, E, Cnm, Snm)
    k4 = dt * _dxdt_jit(x + k3, u, p, r_moon, r_sun, E, Cnm, Snm)

    return x + (k1 + 2 * k2 + 2 * k3 + k4) / 6, x + k3

@njit(cache=True)
def _rk4_n_jit(x, u, dt, p, r_moon, r_sun, E, Cnm, Snm):
    # One RK4 step per row of the ephemeris inputs, returns all states starting with x
    out = np.empty((r_moon.shape[0] + 1, x.shape[0]))
    out[0] = x
    for k in range(r_moon.shape[0]):
        out[k + 1], _ = _rk4_jit(out[k], u, dt, p, r_moon[k], r_sun[k], E[k], Cnm, Snm)
    return out

@lru_cache(maxsize=None)
def _read_gravity_coeffs(path: str) -> Tuple[NDArray, NDArray]:
    Cnm = np.zeros((361, 361), dtype=np.float64)
    Snm = np.zeros((361, 361), dtype=np.float64)

    with open(path, "r") as fid:
        for n in range(361):
            for m in range(n + 1):
                temp = np.fromstring(fid.readline(), sep=" ")
                Cnm[n, m] = temp[2]
                Snm[n, m] = temp[3]

    Cnm.flags.writeable = False
    Snm.flags.writeable = False
    return Cnm, Snm

def parse_np_array(s: str):
    s = s.replace("[", " ").replace("]", " ")
    s = s.replace("\n", " ")
    s = s.replace("...", "nan")

    nums = re.split(r"\s+", s)
    out = []
    for x in nums:
        if x.strip() == "":
            continue
        out.append(float(x))

    return np.array(out)

class DynamicsConfig(BaseModel):
    """
    Combined configuration for debris dynamics parameters and physical constants.
    """
    model_config = ConfigDict(arbitrary_types_allowed=True)

    flag_rtn_thrust: bool = Field(..., description="Use RTN unit vectors")
    flag_mass_loss: bool = Field(..., description="Enable mass loss modelling")
    flag_pert_moon: bool = Field(..., description="Include lunar perturbations")
    flag_pert_sun: bool = Field(..., description="Include solar perturbations")
    flag_pert_srp: bool = Field(..., description="Include solar radiation pressure")
    flag_pert_drag: bool = Field(..., description="Include atmospheric drag")
    flag_pert_irr_grav: bool = Field(..., description="Include Earth's J2 perturbation")
    eph_time_0: float = Field(..., description="Epoch time (MJD) for initial state")

    f_max: float = Field(..., gt=0, description="Maximum thrust [N]")
    m: float = Field(..., gt=0, description="Mass [kg]")

    Isp: float = Field(..., gt=0, description="Specific impulse [s]")
    Ad: float = Field(..., gt=0, description="Drag area [m²]")
    Cd: float = Field(..., gt=0, description="Drag coefficient")
    Cr: float = Field(..., gt=0, description="Reflectivity coefficient")
    As: float = Field(..., gt=0, description="Sunlit area [m²]")
    mf: float = Field(..., gt=0, description="Fuel mass [kg]")

    Cnm: NDArray = Field(
        default_factory=lambda: np.empty((361, 361)),
        description="Gravity field cosine coefficients"
    )
    Snm: NDArray = Field(
        default_factory=lambda: np.empty((361, 361)),
        description="Gravity field sine coefficients"
    )
    
    GM_Earth: float = Field(default=3.986004415e14, description="Earth GM [m³/s²]")
    GM_Sun: float = Field(default=1.327124400412794e20, description="Sun GM [m³/s²]")
    GM_Moon: float = Field(default=4.902800192171394e12, description="Moon GM [m³/s²]")
    g0: float = Field(default=9.807, description="Standard gravity [m/s²]")

    omega_Earth: float = Field(default=7.292115146706388e-05, description="Earth rotation rate [rad/s]")
    R_Sun: float = Field(default=696000000, description="Solar radius [m]")
    R_Moon: float = Field(default=1738000, description="Lunar radius [m]")
    f_Earth: float = Field(default=1/298.257223563, description="Earth flattening factor")
    R_Earth: float = Field(default=6378136.3, description="Earth radius [m]")
    P: float = Field(default=4.51e-6, description="Solar radiation pressure at 1 AU [N/m²]")

    AU: float = Field(default=149597870699.999988, description="Astronomical unit [m]")
    c_light: float = Field(default=299792457.999999984, description="Speed of light [m/s]")
    j2: float = Field(default=0.00108263, description="Earth’s J2 coefficient")
    
    
    @field_validator("Cnm", "Snm", mode="before")
    def parse_matrix(cls, v):
        if isinstance(v, str):
            return parse_np_array(v)     
        return v
    



class Dynamics():
    
    """
    Satellite dynamics model including gravitational, environmental, and
    thrust perturbations.

    :ivar cfg: Dynamics configuration containing model options, satellite
        properties, and physical constants.
    :vartype cfg: DynamicsConfig

    :ivar m: Current satellite mass [kg].
    :vartype m: float

    :ivar r: Current satellite position vector in the ECI frame [m].
    :vartype r: NDArray

    :ivar v: Current satellite velocity vector in the ECI frame [m/s].
    :vartype v: NDArray

    :ivar u: Current thrust command vector [N].
    :vartype u: NDArray

    :ivar t: Current elapsed simulation time from the initial epoch [s].
    :vartype t: float

    :ivar rho: Current atmospheric density at the satellite location [kg/m³].
    :vartype rho: float

    :ivar u_thruster_eci: Thrust vector expressed in the ECI frame [N].
    :vartype u_thruster_eci: NDArray

    :ivar u_thruster_rtn: Thrust vector expressed in the RTN frame [N].
    :vartype u_thruster_rtn: NDArray
    """
    
    def __init__(
        self, 
        cfg:DynamicsConfig
    ):
        self.cfg = cfg
        self.m = self.cfg.m

        for key, value in cfg.model_dump().items():
            setattr(self, key, value)
        
        if self.cfg.flag_pert_irr_grav:
            original_cwd = os.getcwd()
            os.chdir(os.path.dirname(os.path.abspath(__file__)))
            os.chdir("..")
            self.read_space_weather(file="spice_kernels/GGM03C.txt")
            os.chdir(original_cwd)
        else:
            pass

        c = self.cfg
        self._jit_p = np.array([
            c.flag_rtn_thrust, c.flag_mass_loss, c.flag_pert_moon, c.flag_pert_sun, c.flag_pert_srp,
            c.flag_pert_drag, c.flag_pert_irr_grav, self.m, c.f_max, c.g0, c.Isp, c.Ad, c.Cd, c.Cr, c.As,
            c.GM_Earth, c.GM_Moon, c.GM_Sun, c.R_Earth, c.R_Sun, c.omega_Earth, c.P, c.AU
        ], dtype=np.float64)

    # Initalise ephemeris time and weather data 

    # Weather data_SPICE
    def read_space_weather(self, file: str) -> None:
        # Allocate fresh arrays
        Cnm, Snm = _read_gravity_coeffs(os.path.abspath(file))
        self.cfg.Cnm = Cnm.copy()
        self.cfg.Snm = Snm.copy()
                                                
    # Reference Frame TF
    def _DCM_eci2rtn(
        self,
        r: NDArray, 
        v: NDArray
    )->NDArray:
        """
        DCM from the ECI frame to the RTN frame.

        :param r: Position vector in the ECI frame with shape (3,) [m].
        :type r: NDArray
        :param v: Velocity vector in the ECI frame with shape (3,) [m/s].
        :type v: NDArray

        :return: DCM from the ECI frame to the RTN frame with shape (3, 3).
        :rtype: NDArray
        """
        #Hill frame Transformation DCM from ECI to RTN
        r_norm = r / _norm(r)
        v_norm = v / _norm(v)
        # Orbit normal
        h = np.array([
            r_norm[1]*v_norm[2] - r_norm[2]*v_norm[1],
            r_norm[2]*v_norm[0] - r_norm[0]*v_norm[2],
            r_norm[0]*v_norm[1] - r_norm[1]*v_norm[0],
        ])
        h_norm = h / _norm(h)
        # Orbit tangential
        t_norm = np.array([
            h_norm[1]*r_norm[2] - h_norm[2]*r_norm[1],
            h_norm[2]*r_norm[0] - h_norm[0]*r_norm[2],
            h_norm[0]*r_norm[1] - h_norm[1]*r_norm[0],
        ])
        return np.vstack((r_norm, t_norm, h_norm))
    
    def _DCM_eci2ecef(
        self
    )->NDArray:
        return _DCM_eci2ecef_cached(self._currentET())
    
    # For plotting
    def action_rtn_to_eci(
        self
    )->NDArray:
        u_thruster_rtn = self.u
        DCM_eci2rtn = self._DCM_eci2rtn(self.r, self.v)
        u_thruster_eci = DCM_eci2rtn.T @ u_thruster_rtn
        return u_thruster_eci

    def action_eci_to_rtn(
        self
    )->NDArray:
        u_thruster_eci = self.u
        DCM_eci2rtn = self._DCM_eci2rtn(self.r, self.v)
        u_thruster_rtn = DCM_eci2rtn @ u_thruster_eci
        u_thruster_rtn = np.clip(u_thruster_rtn, -self.cfg.f_max, self.cfg.f_max)
        
        return u_thruster_rtn

    def _currentET(self):
        return self.cfg.eph_time_0 + self.t

    # Celestial Bodies Positions
    def _r_moon_eci(self)->NDArray:
        return _spkpos_cached('MOON', self._currentET())

    def _r_sun_eci(self)->NDArray:
        return _spkpos_cached('SUN', self._currentET())
    
    
    def _irregularGrav(
        self, 
        r: NDArray, 
        n_max:int,
        m_max:int
    )->NDArray:
        """
        Irregular Earth gravity calculation.

        :param r: Position vector in the ECI frame with shape (3,) [m].
        :type r: NDArray
        :param n_max: Maximum degree of the spherical harmonic expansion.
        :type n_max: int
        :param m_max: Maximum order of the spherical harmonic expansion 
        :type m_max: int

        :return: Irregular gravitational acceleration in the ECI frame with shape (3,).
        :rtype: NDArray
        """
        # Earth-fixed position
        E = self._DCM_eci2ecef()
        r_bf = np.dot(E, r)

        # Auxiliary quantities
        d = _norm(r_bf)  # distance
        latgc = np.arcsin(r_bf[2] / d)
        lon = np.arctan2(r_bf[1], r_bf[0])

        pnm, dpnm = self._legrende(n_max, m_max, latgc)
        Cnm = self.cfg.Cnm[:n_max+1, :m_max+1].tolist()
        Snm = self.cfg.Snm[:n_max+1, :m_max+1].tolist()
        cos_ml = [float(np.cos(m * lon)) for m in range(m_max+1)]
        sin_ml = [float(np.sin(m * lon)) for m in range(m_max+1)]
        GM = self.cfg.GM_Earth
        R = self.cfg.R_Earth

        dUdr = 0
        dUdlatgc = 0
        dUdlon = 0

        for n in range(n_max+1):
            b1 = (-GM / d ** 2) * (R / d) ** n * (n + 1)
            b2 = (GM / d) * (R / d) ** n
            q1 = q2 = q3 = 0
            for m in range(m_max+1):
                cs = Cnm[n][m] * cos_ml[m] + Snm[n][m] * sin_ml[m]
                q1 += pnm[n][m] * cs
                q2 += dpnm[n][m] * cs
                q3 += m * pnm[n][m] * (Snm[n][m] * cos_ml[m] - Cnm[n][m] * sin_ml[m])
            dUdr += q1 * b1
            dUdlatgc += q2 * b2
            dUdlon += q3 * b2

        # Body-fixed acceleration
        x, y, z = r_bf.tolist()
        r2xy = x ** 2 + y ** 2
        sqrt_r2xy = math.sqrt(r2xy)

        ax = (1 / d * dUdr - z / (d ** 2 * sqrt_r2xy) * dUdlatgc) * x - (1 / r2xy * dUdlon) * y
        ay = (1 / d * dUdr - z / (d ** 2 * sqrt_r2xy) * dUdlatgc) * y + (1 / r2xy * dUdlon) * x
        az = 1 / d * dUdr * z + sqrt_r2xy / (d ** 2) * dUdlatgc

        a_bf = np.array([ax, ay, az])

        # Inertial acceleration
        a = np.dot(E.T, a_bf)

        return a
    
    def _legrende(
        self,
        n_max:int,
        m_max:int,
        latgc:float
    )->Tuple[NDArray, NDArray]:
        """
        Compute the associated Legendre polynomials.

        :param n_max: Maximum degree of the spherical harmonic expansion.
        :type n_max: int
        :param m_max: Maximum order of the spherical harmonic expansion.
        :type m_max: int
        :param latgc: Geocentric latitude [rad].
        :type latgc: float

        :return: Associated Legendre polynomials and their derivatives with
                respect to geocentric latitude, both as nested lists indexed
                [n][m] with shape (n_max + 1, m_max + 1).
        :rtype: Tuple[list, list]
        """
        pnm = [[0.0] * (m_max + 1) for _ in range(n_max + 1)]
        dpnm = [[0.0] * (m_max + 1) for _ in range(n_max + 1)]

        pnm[0][0] = 1.0
        dpnm[0][0] = 0.0

        cos_fi = float(np.cos(latgc))
        sin_fi = float(np.sin(latgc))

        pnm[1][1] = math.sqrt(3) * cos_fi
        dpnm[1][1] = -math.sqrt(3) * sin_fi

        for i in range(2, n_max + 1):
            pnm[i][i] = math.sqrt((2 * i + 1) / (2 * i)) * cos_fi * pnm[i - 1][i - 1]
            dpnm[i][i] = math.sqrt((2 * i + 1) / (2 * i)) * (
                        (cos_fi * dpnm[i - 1][i - 1]) - (sin_fi * pnm[i - 1][i - 1]))

        for i in range(1, n_max + 1):
            pnm[i][i - 1] = math.sqrt(2 * i + 1) * sin_fi * pnm[i - 1][i - 1]
            dpnm[i][i - 1] = (math.sqrt(2 * i + 1) *
                              ((cos_fi * pnm[i - 1][i - 1]) + (sin_fi * dpnm[i - 1][i - 1])))

        j = 0
        k = 2

        while True:
            for i in range(k, n_max + 1):
                pnm[i][j] = math.sqrt((2 * i + 1) / ((i - j) * (i + j))) * (
                            (math.sqrt(2 * i - 1) * sin_fi * pnm[i - 1][j]) - (
                                math.sqrt(((i + j - 1) * (i - j - 1)) / (2 * i - 3)) * pnm[i - 2][j]))
                dpnm[i][j] = math.sqrt((2 * i + 1) / ((i - j) * (i + j))) * (
                            (math.sqrt(2 * i - 1) * sin_fi * dpnm[i - 1][j]) + (
                                math.sqrt(2 * i - 1) * cos_fi * pnm[i - 1][j]) - (
                                        math.sqrt(((i + j - 1) * (i - j - 1)) / (2 * i - 3)) * dpnm[i - 2][j]))
            j += 1
            k += 1

            if j > m_max:
                break

        return pnm, dpnm

    def _j2_acc(self)->NDArray:
        
        r_norm = np.linalg.norm(self.r)
        d1 = - (3 / 2) * self.cfg.j2 * self.cfg.R_Earth ** 2 * self.cfg.GM_Earth / (r_norm ** 5)
        d2 = 1 - 5 * self.r[2] ** 2 / (r_norm ** 2)
        aj2_x = self.r[0] * d1 * d2
        aj2_y = self.r[1] * d1 * d2
        aj2_z = self.r[2] * d1 * (d2 + 2)
        # print(np.array([aj2_x, aj2_y, aj2_z]))
        return np.array([aj2_x, aj2_y, aj2_z])
    
    def _a_thruster(self)->NDArray:
        
        if self.cfg.flag_rtn_thrust: 
            if self.m <= 0 or self.u is None:
                a_thruster_rtn = np.array([0,0,0])
                
                self.u_thruster_eci = np.array([0,0,0])
                self.u_thruster_rtn = np.array([0,0,0])

            elif not self.u.any():
                a_thruster_eci = np.zeros((3, 1))

                self.u_thruster_eci = np.zeros((3, 1))
                self.u_thruster_rtn = np.zeros(3)

                return a_thruster_eci

            else:
                a_thruster_rtn = self.u/self.m
                DCM_eci2rtn = self._DCM_eci2rtn(self.r, self.v)
                a_thruster_eci = DCM_eci2rtn.T @ a_thruster_rtn.reshape(3, 1)
                
                self.u_thruster_eci = a_thruster_eci*self.m
                self.u_thruster_rtn = a_thruster_rtn*self.m
                
                return a_thruster_eci
        
        else:
            if self.m <= 0 or self.u is None:
                a_thruster_eci = np.array([0,0,0])
                
                self.u_thruster_eci = np.array([0,0,0])
                self.u_thruster_rtn = np.array([0,0,0])

            else:
                a_thruster_eci = self.u/self.m

                DCM_eci2rtn = self._DCM_eci2rtn(self.r, self.v)
                a_thruster_rtn = DCM_eci2rtn @ a_thruster_eci.reshape(3, 1)
                a_thruster_rtn = np.clip(a_thruster_rtn, -self.cfg.f_max/self.m, self.cfg.f_max/self.m)
                a_thruster_eci = DCM_eci2rtn.T @ a_thruster_rtn.reshape(3, 1)

                self.u_thruster_eci = a_thruster_eci*self.m
                self.u_thruster_rtn = a_thruster_rtn*self.m

                return a_thruster_eci
            
    def _a_grav_moon(self) -> NDArray:
        r_moon = self._r_moon_eci()

        d = r_moon - self.r
        return self.cfg.GM_Moon * (
            d / _norm(d) ** 3
            - r_moon / _norm(r_moon) ** 3
        )

    def _a_grav_sun(self) -> NDArray:
        r_sun = self._r_sun_eci()

        d = r_sun - self.r
        return self.cfg.GM_Sun * (
            d / _norm(d) ** 3
            - r_sun / _norm(r_sun) ** 3
        )

    def _a_drag(self)->NDArray:
        self.rho = self._pedm()
        w = self.cfg.omega_Earth
        r = self.r
        v_rel = self.v - np.array([0 * r[2] - w * r[1], w * r[0] - 0 * r[2], 0 * r[1] - 0 * r[0]])
        v_rel_norm = _norm(v_rel)
        return - 1 / 2 * ((self.cfg.Ad * self.cfg.Cd) /
                          self.m) * self.rho * v_rel_norm**2 * (v_rel / v_rel_norm)

    def _pedm(self)->float:
        """
        Piece-wise exponential density model

        :return: Atmospheric density at the current satellite altitude [kg/m³].
        :rtype: float
        """
        
        h = _norm(self.r) - self.cfg.R_Earth
        # Convert h to kilometers
        h = h / 1000
        # Determine the appropriate parameters based on the value of h
        if 0 <= h < 25:
            h0 = 0
            rho0 = 1.225
            H = 7.249
        elif 25 <= h < 30:
            h0 = 25
            rho0 = 3.899e-2
            H = 6.349
        elif 30 <= h < 40:
            h0 = 30
            rho0 = 1.774e-2
            H = 6.682
        elif 40 <= h < 50:
            h0 = 40
            rho0 = 3.972e-3
            H = 7.554
        elif 50 <= h < 60:
            h0 = 50
            rho0 = 1.057e-3
            H = 8.382
        elif 60 <= h < 70:
            h0 = 60
            rho0 = 3.206e-4
            H = 7.714
        elif 70 <= h < 80:
            h0 = 70
            rho0 = 8.770e-5
            H = 6.549
        elif 80 <= h < 90:
            h0 = 80
            rho0 = 1.905e-5
            H = 5.799
        elif 90 <= h < 100:
            h0 = 90
            rho0 = 3.396e-6
            H = 5.382
        elif 100 <= h < 110:
            h0 = 100
            rho0 = 5.297e-7
            H = 5.877
        elif 110 <= h < 120:
            h0 = 110
            rho0 = 9.661e-8
            H = 7.263
        elif 120 <= h < 130:
            h0 = 120
            rho0 = 2.438e-8
            H = 9.473
        elif 130 <= h < 140:
            h0 = 130
            rho0 = 8.484e-9
            H = 12.636
        elif 140 <= h < 150:
            h0 = 140
            rho0 = 3.845e-9
            H = 16.149
        elif 150 <= h < 180:
            h0 = 150
            rho0 = 2.070e-9
            H = 22.523
        elif 180 <= h < 200:
            h0 = 180
            rho0 = 5.464e-10
            H = 29.740
        elif 200 <= h < 250:
            h0 = 200
            rho0 = 2.789e-10
            H = 37.105
        elif 250 <= h < 300:
            h0 = 250
            rho0 = 7.248e-11
            H = 45.546
        elif 300 <= h < 350:
            h0 = 300
            rho0 = 2.418e-11
            H = 53.628
        elif 350 <= h < 400:
            h0 = 350
            rho0 = 9.518e-12
            H = 53.298
        elif 400 <= h < 450:
            h0 = 400
            rho0 = 3.725e-12
            H = 58.515
        elif 450 <= h < 500:
            h0 = 450
            rho0 = 1.585e-12
            H = 60.828
        elif 500 <= h < 600:
            h0 = 500
            rho0 = 6.967e-13
            H = 63.822
        elif 600 <= h < 700:
            h0 = 600
            rho0 = 1.454e-13
            H = 71.835
        elif 700 <= h < 800:
            h0 = 700
            rho0 = 3.614e-14
            H = 88.667
        elif 800 <= h < 900:
            h0 = 800
            rho0 = 1.170e-14
            H = 124.64
        elif 900 <= h < 1000:
            h0 = 900
            rho0 = 5.245e-15
            H = 181.05
        elif 1000 <= h:
            h0 = 1000
            rho0 = 3.019e-15
            H = 268.00
        else:
            h0 = 1000
            rho0 = 3.019e-15
            H = 268.00

        # Calculate and return the density
        rho = rho0 * np.exp(-(h - h0) / H)
        return rho

    def _a_srp(self) -> NDArray:
        # Solar radiation pressure.
        # Dual conical shadow model (Montenbrück & Gill 2000).

        r_sun = self._r_sun_eci()
        s = self.r
        d = r_sun - s

        d_norm = _norm(d)
        s_norm = _norm(s)

        a = np.arcsin(self.cfg.R_Sun / d_norm)
        b = np.arcsin(self.cfg.R_Earth / s_norm)
        c = np.arccos(np.dot(-s, d) / (s_norm * d_norm))

        X = (c**2 + a**2 - b**2) / (2 * c)
        Y = np.sqrt(a**2 - X**2)
        A = (
            a**2 * np.arccos(X / a)
            + b**2 * np.arccos((c - X) / b)
            - c * Y
        )

        if c >= a + b:
            nu = 1
        elif abs(a - b) < c < a + b:
            nu = 1 - A / (np.pi * a**2)
        elif c < b - a and b > a:
            nu = 0
        elif c < a - b and a > b:
            nu = 1 - (b**2 / a**2)
        else:
            nu = 0

        return (
            nu
            * self.cfg.P
            * self.cfg.AU**2
            * self.cfg.Cr
            * self.cfg.As
            / self.m
            * (s - r_sun)
            / _norm(s - r_sun)**3
        )
        
    def _a_grav(
        self, 
        flag:int=0
    )->NDArray:
        """
        Compute the Earth's gravitational acceleration.

        :param flag: Gravity model selector (0: point mass, 1: 20x20, 2: 2x2).
        :type flag: int

        :return: Gravitational acceleration in the ECI frame with shape (3,) [m/s^2].
        :rtype: NDArray
        """
        if flag == 1:
            return self._irregularGrav(self.r,20,20)
        elif flag == 2:
            return self._irregularGrav(self.r,2,2)
        elif flag == 0:
            return (-self.cfg.GM_Earth / (_norm(self.r) ** 3)) * self.r
        
    def _total_acc(self)->NDArray:
        
        pert_sun = np.zeros(3)
        pert_moon = np.zeros(3)
        pert_srp = np.zeros(3)
        pert_drag = np.zeros(3)
        
        if self.cfg.flag_pert_moon:
            pert_moon  = self._a_grav_moon()
            
        if self.cfg.flag_pert_sun:
            pert_sun  = self._a_grav_sun()
            
        if self.cfg.flag_pert_srp:
            pert_srp  = self._a_srp()
            
        if self.cfg.flag_pert_drag:
            pert_drag = self._a_drag()
            
        if self.cfg.flag_pert_irr_grav:
            gravity = self._a_grav(2)
        else:
            gravity = self._a_grav(0)

        thrust = np.squeeze(self._a_thruster())
            
        return (gravity
                + thrust
                + pert_moon
                + pert_sun
                + pert_srp
                + pert_drag
                )

    def _massflow(self)->float:
        if self.cfg.flag_mass_loss:
            return -np.linalg.norm(self._a_thruster() * self.m)/(self.cfg.g0 * self.cfg.Isp)
        else:
            return 0
    
    
    def get_current_pertubration_forces(
        self,
        x:NDArray,
        t:float
    )->Tuple[NDArray,NDArray,NDArray,NDArray,NDArray]: 
        """
        Get current perturbation forces

        :param x: space object position and velocity with shape (6,)
        :type x: NDArray
        :param t: relative elapsed time from starting ephemeris time
        :type t: float

        :return: gravity, moon, sun, srp, air drag
        :rtype: Tuple[NDArray, NDArray, NDArray, NDArray, NDArray]
        """
        
        self.r = x[:3]
        self.v = x[3:6]
        self.t = t
        
        return  self._a_grav(2),\
                self._a_grav_moon(),\
                self._a_grav_sun(),\
                self._a_srp(),\
                self._a_drag()
                

    def get_lat_lon(
        self, 
        r:NDArray
    )->Tuple[float,float]:
        """
        Get satellite geocentric latitude and longitude.

        :param r: Position vector in the ECI frame with shape (3,) [m].
        :type r: NDArray

        :return: Latitude and longitude [rad].
        :rtype: Tuple[float, float]
        """
        
        E = self._DCM_eci2ecef()
        
        # Earth-fixed position
        r_bf = np.dot(E, r)

        # Auxiliary quantities
        d = np.linalg.norm(r_bf)  # distance
        lat = np.arcsin(r_bf[2] / d)
        lon = np.arctan2(r_bf[1], r_bf[0])
        
        return lat,lon

    
    def dxdt(
        self,
        x: NDArray,
        u:NDArray,
        t:float
    )-> NDArray: 
        
        self.r = x[:3]
        self.v = x[3:6]
        self.u = u
        self.t = t
        
        return np.concatenate((self.v, self._total_acc(), [self._massflow()]),axis=0)

    def propagate(
        self,
        x:NDArray,
        u:NDArray,
        t:float,
        dt:float, 
        rk4_flag:bool=True
    )->NDArray:
        
        u = np.clip(u,-self.cfg.f_max,self.cfg.f_max)

        if rk4_flag:
            self.t = t
            r_moon = self._r_moon_eci() if self.cfg.flag_pert_moon else np.zeros(3)
            r_sun = self._r_sun_eci() if (self.cfg.flag_pert_sun or self.cfg.flag_pert_srp) else np.zeros(3)
            if self.cfg.flag_pert_irr_grav:
                E, Cnm, Snm = self._DCM_eci2ecef(), self.cfg.Cnm, self.cfg.Snm
            else:
                E = Cnm = Snm = np.eye(3)

            x_next, x_last_stage = _rk4_jit(
                np.asarray(x, dtype=np.float64), np.asarray(u, dtype=np.float64), float(dt),
                self._jit_p, np.asarray(r_moon), np.asarray(r_sun), np.asarray(E), Cnm, Snm
            )

            self.r = x_last_stage[:3]
            self.v = x_last_stage[3:6]
            self.u = u
            self._a_thruster()

            return x_next
        else:
            return PropagatorModels.rk8mod(x, u, self.dxdt, dt, t)

    def propagate_n(
        self,
        x:NDArray,
        u:NDArray,
        t:NDArray,
        dt:float
    )->NDArray:
        """
        RK4 propagation with constant u over the times t in a single JIT call.
        Same result as calling propagate once per entry of t, but thrust records are not updated.

        :return: (len(t)+1, 7) states, starting with x
        """
        u = np.clip(u,-self.cfg.f_max,self.cfg.f_max)
        et = [self.cfg.eph_time_0 + ti for ti in t]

        r_moon = np.array([_spkpos_cached('MOON', e) for e in et]) if self.cfg.flag_pert_moon else np.zeros((len(et), 3))
        r_sun = np.array([_spkpos_cached('SUN', e) for e in et]) if (self.cfg.flag_pert_sun or self.cfg.flag_pert_srp) else np.zeros((len(et), 3))
        if self.cfg.flag_pert_irr_grav:
            E, Cnm, Snm = np.array([_DCM_eci2ecef_cached(e) for e in et]), self.cfg.Cnm, self.cfg.Snm
        else:
            E, Cnm, Snm = np.tile(np.eye(3), (len(et), 1, 1)), np.eye(3), np.eye(3)

        return _rk4_n_jit(
            np.asarray(x, dtype=np.float64), np.asarray(u, dtype=np.float64), float(dt),
            self._jit_p, r_moon.reshape(-1, 3), r_sun.reshape(-1, 3), E.reshape(-1, 3, 3), Cnm, Snm
        )

