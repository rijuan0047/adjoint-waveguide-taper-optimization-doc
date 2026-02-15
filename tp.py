import meep as mp
import meep.adjoint as mpa
import numpy as np
from autograd import numpy as npa
from autograd import tensor_jacobian_product
import nlopt
import os
import json
import matplotlib.pyplot as plt

os.makedirs("png", exist_ok=True)

resolution = 20
w1 = 1
w2 = 10

l = 7

l_taper = 20

d_air = 2
dpml = 2
sy = 2 * dpml + d_air + d_air + w2
sx = 2 * dpml + 2 * l + l_taper

cell_size = mp.Vector3(sx, sy, 0)
source_center = mp.Vector3(-16, 0, 0)

pml_layers = [mp.PML(dpml)]

fcen = 1 / 1.55

sources = [
    mp.EigenModeSource(
        mp.GaussianSource(fcen, fwidth=0.2 * fcen),
        center=source_center,
        size=mp.Vector3(y=sy - 2 * dpml - 1),
    )
]

# design region

SiO2 = mp.Medium(index=1.4)
Si = mp.Medium(index=3.4)

design_region_resolution = resolution

Nx = int(l_taper * design_region_resolution) + 1

Ny = int(w2 * design_region_resolution) + 1

design_variables = mp.MaterialGrid(mp.Vector3(Nx, Ny), SiO2, Si, grid_type = "U_MEAN")
deisgn_region = mpa.DesignRegion(
    design_variables,
    volume=mp.Volume(center=mp.Vector3(), size=mp.Vector3(l_taper, w2, 0)),
)

geometry = [
    mp.Block(
        size=mp.Vector3(l, w1, 0),
        center=mp.Vector3(-l_taper / 2 - l / 2),
        material=mp.Medium(index=3.4),
    ),
    mp.Block(
        center=deisgn_region.center, size=deisgn_region.size, material=design_variables
    ),
    mp.Block(
        size=mp.Vector3(l, w2, 0),
        center=mp.Vector3(l_taper / 2 + l / 2),
        material=mp.Medium(index=3.4),
    ),
]


sim = mp.Simulation(
    cell_size=cell_size,
    boundary_layers=pml_layers,
    sources=sources,
    resolution=resolution,
    dimensions=2,
    geometry=geometry,
)


TE0 = mpa.EigenmodeCoefficient(
    sim, mp.Volume(center=mp.Vector3(12, 0), size=mp.Vector3(y=w2 + 1)), mode=1
)

TE_source = mpa.EigenmodeCoefficient(
    sim,
    mp.Volume(center=mp.Vector3(-13, 0, 0) , size=mp.Vector3(y=w1+1)),
    mode=1
)


obj_list = [TE_source, TE0]

# the objective function 

def J(source, out):
    eps = 1e-9

    source = source[0]   # source returns array of one element
    out = out[0]

    return npa.abs(out)**2 / (npa.abs(source)**2 + eps)

eta_e = 0.55
eta_i = 0.5
eta_d = 1 - eta_e
minimum_length = 0.1

filter_radius = mpa.get_conic_radius_from_eta_e(minimum_length, eta_e)

# the design passed by filter and projection

def mapping(x, eta, beta):

    # filter

    filtered_field = mpa.conic_filter(
        x, filter_radius, l_taper, w2, design_region_resolution
    )

    # projection 

    projection_field = mpa.tanh_projection(filtered_field, beta, eta)
    projection_field = 0.5 * (npa.fliplr(projection_field) + projection_field)

    return projection_field.flatten()


opt = mpa.OptimizationProblem(
    simulation=sim,
    objective_functions=J,
    objective_arguments=obj_list,
    design_regions=[deisgn_region],
    frequencies=[fcen],
    decay_by=1e-2,

)

sim.plot2D()
plt.show()

# the initial design 

# np.random.seed(1)
# x0 = np.random.rand(Nx * Ny)

x_lin = np.linspace(0, 1, Nx)[:, np.newaxis]      # shape: Nx × 1 [ (401, ) ]
x0_2d = np.repeat(x_lin, Ny, axis=1)        # shape: Nx × Ny [ (401, 201) ]
x0 = x0_2d.flatten()

x0_2d = np.zeros((Nx, Ny)) 

y = np.linspace(-w2/2, w2/2, Ny)

for i in range(Nx):
    frac = i / (Nx - 1)
    width = w1 + frac * (w2 - w1)
    half = width / 2

    inside = np.abs(y) <= half # inside : a 1D array [inside shape:  (201,)], [x0_2d shape:  (401, 201)]

    # print(" x0_2d shape: ", x0_2d.shape ) 

    x0_2d[i, inside] = 0.45 # touching only the row i, it was initially as a 0 row vector, now values according to binary vector 'inside'
    x0_2d[i, ~inside] = 0.55 # tilda operator negates the entire boolean array whearas not operator negates a single value 
 
x0 = x0_2d.flatten()

opt.update_design([x0])
opt.plot2D(True)
plt.show()

evaluation_history = []
cur_itr = [0]

eff_history = []
history = []

def f(v, gradient, cur_beta):
    print(f"current iter : {cur_itr[0] + 1}")

    f0, dJ_du = opt([mapping(v, eta_i, cur_beta)]) # f0 is fitness value ( from meep example )

    eff = float(np.real(f0))

    eff_history.append(eff)

    design = mapping(v, eta_i, cur_beta).reshape(Nx, Ny)

    si_strong = design > 0.9
    air_strong = design < 0.1

    si_ratio = float(np.mean(si_strong))
    air_ratio = float(np.mean(air_strong))
    gray_ratio = 1.0 - si_ratio - air_ratio
    binarity = si_ratio + air_ratio

    entry = {
        "iteration": int(cur_itr[0] + 1),
        "beta": float(cur_beta),
        "fitness": float(eff),
        "binarity": float(binarity)
    }

    history.append(entry)

    with open ("history.json", "w") as f:
        json.dump(history, f, indent = 2)

    if gradient.size > 0:
        g = gradient[:] = tensor_jacobian_product(mapping, 0)(
            v, eta_i, cur_beta, dJ_du
        )

        gradient[:] = np.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0)

    evaluation_history.append(np.max(np.real(f0)))

    cur_itr[0] = cur_itr[0] + 1

    fig = plt.figure()
    ax = plt.gca()  # gca : get current axes, either grabs the current axes (the plot) or creates a new one if none exists

    opt.plot2D()
    
    png_name = f"png/iter_{cur_itr[0]:04d}.png"
    plt.savefig(png_name, dpi=200, bbox_inches="tight") # bounding box inches  tight: it crops the4 extra whitespace 
    plt.close()

    design = mapping(v, eta_i, cur_beta).reshape(Nx, Ny)

    return float(np.real(f0))

algorithm = nlopt.LD_MMA

n = Nx * Ny  # number of parameters ( bits / pixels in this case )

# initial guess

x = np.ones(n) * 0.5
# x = x0

lb = np.zeros(n)
ub = np.ones(n)

cur_beta = 4
beta_scale = 2
num_betas = 10
update_factor = 12


for iters in range(num_betas):
    solver = nlopt.opt(algorithm, n)
    solver.set_lower_bounds(lb)
    solver.set_upper_bounds(ub)

    solver.set_max_objective(lambda a, g: f(a, g, cur_beta))
    solver.set_maxeval(update_factor)

    x[:] = solver.optimize(x)

    cur_beta *= beta_scale
