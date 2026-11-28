# Steady two-layer conduction

Run `python examples/two_layer_conduction.py` from TensorPhysics in a Python
environment containing TensorFEM, TensorFVM, TensorSPH and TensorDEM. The
command emits JSON with solver source revisions and hashes, independent series
resistance predictions, computed temperatures and fluxes, absolute errors,
tolerances and pass flags. It exits unsuccessfully if any case misses its gate.

The FEM and FVM rows also report `interface_flux_W_m2`, positive left to
right. FEM sums the outward nodal powers on the left element's interface edge.
FVM reads the power on the same face and both one-sided temperatures directly
from the steady energy solver. The represented contact area is 1 m². Each
interface flux is checked against the series resistance prediction in both
directions, with fixed-temperature ends and with external films.

The unit-area slab has two equal 0.5 m layers, a 20 K wall-temperature
difference and zero internal heating. Both heat-flow directions are tested.
For layer conductivities 10 and 1 W/(m K), perfect contact gives an exact
heat-flux magnitude of 36.363636 W/m². FEM, FVM, DEM and layered SPH also exercise a
finite interface resistance of 0.3 m² K/W, with distinct left and right
interface temperatures. The DEM comparison uses prescribed link resistances.

For SPH, both reported wall fluxes come from the particle-to-ghost power
sum, normalized by the represented wall area and the lattice second moment.
The default endpoint harmonic mean produces maximum absolute wall flux
errors of 0.15603, 0.07785 and 0.03888 W/m² at 16, 32 and 64 cells along x
for the forward conductivity-contrast case. With the optional layered
pair resistance, the maximum over both heat-flow directions and all three
meshes was below 1.9e-9 W/m². The option assumes a one-dimensional,
grid-aligned material profile. With a contact resistance of 0.3 m² K/W and
the same 10:1 conductivity contrast, the analytic flux magnitude is
23.529412 W/m² and the interface jump magnitude is 7.058824 K. In the 12
finite-contact SPH runs, one-sided extrapolation from the solved particle
temperatures gave jump errors below 4.1e-11 K. Wall flux errors were below
2.0e-9 W/m².

The CPU float64 verification comprised 60 cases with TensorFEM
`064df7a`, TensorFVM `782f5b99`, TensorDEM `cc343bb` and TensorSPH
`eabc543`.

## Transient FEM, FVM, DEM and SPH with unequal heat capacities

Run `OMP_NUM_THREADS=1 python examples/two_layer_transient.py` for a separate
fixed-wall unit slab with a finite thermal contact, conductivities (1,4) and
volumetric heat capacities (1,256/81). Temperatures are perturbations about
a common reference. Each half starts from a sine profile chosen to satisfy
continuous flux and the contact jump condition and both decay at the same
analytic rate. At t=0.015 s the jump is 0.75365664 K and the change in stored
heat per unit area is +0.02490182 J/m². The verification compares the field
at each solver's own locations, the two interface traces and the integrated
change in stored heat. FEM uses consistent mass, FVM uses cell heat capacities
and face contact conductances, and DEM uses fixed links and lumped nodal
heat capacities. All three use Crank–Nicolson. SPH
uses the calibrated particle operator and explicit midpoint. Each uses three
spatial resolutions (16, 32, 64) with time-step refinement. The script checks
all three errors decrease by a factor above three at each refinement and
checks absolute tolerances on the finest grid.


At 64 cells, FVM maximum temperature, interface-jump and stored-heat change
errors were 0.0001754 K, 0.001723 K and 9.953e-7 J/m², respectively.
FEM, FVM and DEM also compare both native interface temperatures and signed
contact flux at every output time with the analytic decaying mode. At each
step they sum the solver's interval heat and compare with the exact integral
q(0)(1 − exp(−A²t))/A² per unit area, with A = 3π/2. Each maximum error must
fall by a factor above three on refinement. From 64 cells onward the limits
are 0.0006 K, 0.003 W/m² and 0.000025 J/m², respectively. The FVM jump
reported above uses one-sided extrapolation from cell centres.

The independent TensorFVM two-cell relaxation test refines time alone and
verifies the Crank–Nicolson temporal order using an exact exponential.

The DEM chain uses unit cross section, separate nodes on the two sides of
the contact, and prescribed link resistances. Each bulk segment assigns half
its heat capacity to each end. On 64 segments the maximum temperature,
interface-jump and stored-heat errors were 0.0001507 K, 0.0001676 K and
5.890e−6 J/m². The contact network comparison verifies heat transport for
these specified links. For each step, the solver returns signed link heat
from its Crank–Nicolson update. On each side of the contact the benchmark
compares the nodal storage change to the incoming minus outgoing link heat.
The fixed end nodes have zero storage change. The largest absolute residual
across both layers and all four grids was 7.44e-17 J/m² (limit 1e-12 J/m²).
The 128-segment maximum error in cumulative heat through the contact was
1.90e-6 J/m² relative to the integral of the decaying sine mode.

All four methods check the cumulative inward heat on each fixed wall at every
output time (every explicit step for SPH). The exact west and east inputs
are −A and 4·AMPLITUDE·B times (1 − exp(−A²t))/A², respectively.
FEM uses the prescribed-node reaction including the consistent-mass storage
term, FVM uses boundary face heat, DEM uses the end links, and SPH uses
midpoint wall powers. Each wall's maximum absolute error must decrease
more than threefold per refinement and, from 64 cells onward, stay below
0.1% of that wall's final analytic heat magnitude. Each layer also checks
its storage change against wall and contact transfer within 1e-12 J/m²
per step. At 128 cells the larger of the two wall errors was 1.15e-6 J/m²
for FEM, 2.54e-6 for FVM, 1.40e-5 for DEM and 6.75e-6 for SPH.

The benchmark independently integrates the analytic temperature perturbation
over each half slab, weighted by its volumetric heat capacity. At 0.015 s
the exact left and right storage changes are −0.10262838 and +0.12753020
J/m². The net gain of 0.02490182 J/m² masks the opposing changes. The
measured histories accumulate each layer's capacity-weighted temperature
increments. Each layer's maximum absolute error must fall more than threefold
on refinement and, from 64 cells onward, remain below 0.1% of the magnitude
of its own final analytic change. At 128 cells the largest relative error
over both layers was 0.00168% for FEM, 0.00683% for FVM, 0.0140% for DEM
and 0.0130% for SPH.

Add `../TensorDG` to `PYTHONPATH` and run
`python examples/two_layer_transient.py --extended --dg` to include DG
in the same four-grid campaign. The unit-width strip has two transverse
cells, insulated lateral boundaries, degree-one SIPG elements and SDIRK2
time integration. The final DG temperature comparison uses exact axial
cell averages of the sine mode. Interface traces use the face values of
the modal fields, averaged across the strip. For each step the benchmark
integrates the numerical face powers of the stage-weighted field to check
wall and contact heat against the same continuum integrals. At 128 axial
cells the maximum contact heat error was 3.81e-6 J/m². The left and right
storage-change errors were 9.54e-6 and 1.02e-5 J/m², respectively.

With the six sibling solver repositories available, run
`PYTHONPATH=../TensorLBM/src:../TensorDG:../TensorFEM/src:../TensorFVM/src:../TensorDEM/src:../TensorSPH/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python examples/two_layer_transient.py --extended --dg --lbm`.
D3Q7 uses the exact initial cell averages, material gradients and local BGK
relaxation times. Each streaming step transfers equal heat across the contact
with the two prescribed capacities. The wall heats use each wall's adjacent
material capacity. The reference for the step flux is its exact time average.
The endpoint flux estimate extrapolates the last two step means linearly.

LBM uses the SPH grid-scaled flux and cumulative heat limits for the step
diagnostics. Its total storage error limit is 1e-5 J/m² at 128 cells and
four times that at 64 cells. The report also indicates whether the fixed
1e-5 target is met on each mesh. Measured total storage errors at 64 and
128 were 2.36e-5 and 5.93e-6 J/m². All refinement checks use the same
threefold minimum error reduction as the other solvers.

For FVM, DG and LBM the report integrates heat through every axial interior
face at each output time and compares it with the time integral of the local
Fourier flux of the sine mode. Each column independently checks storage
against the difference of its two signed face heats, including the end walls.
DG sums both transverse rows before the column check. LBM uses the actual
populations after applying the material contact. The per-step column balance
limit is 1e-12 J/m². The maximum accumulated face error must decrease more
than threefold per refinement and stay below 1e-4 J/m² from 64 cells onward.

Run `PYTHONPATH=../TensorDG OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python examples/dg_transverse_contact_decay.py`
for a two-dimensional check of each DG cell. The axial temperature mode is
sin(3πx/2) in the left half and −sin(3π(1−x)/2)/4 in the right. Both
conductivity and volumetric capacity increase fourfold on the right. The mode
is multiplied by cos(πy) and decays at rate (3π/2)²+π². The upper and lower
halves therefore transfer heat in opposite directions across the contact.
The check compares cumulative face heat per unit area to the space- and
time-integrated Fourier solution and balances the four signed face heats
against the storage change of each unit-depth cell at every step.

Include `../TensorFVM/src` in `PYTHONPATH` and pass `--with-fvm` to
verify both DG and FVM on the same four grids. FVM uses exact initial
cell averages, Crank–Nicolson stepping, and its integrated face heats.
For a 64×32 mesh, the maximum cumulative contact heat errors are
1.50e-5 J/m² for DG and 3.11e-5 J/m² for FVM.

Include `../TensorLBM/src` in `PYTHONPATH` and pass `--with-lbm` for
D3Q7. It uses square cells on an nx×nx lattice, then combines pairs of
adjacent rows to match the nx×(nx/2) measurement grid. Axial face heats
sum over both rows and transverse face heats use their outer edges.
Every lattice substep also checks the four-face balance of every native
cell. The primary run uses relaxation time 0.74. The report separately
records the double-time-step sensitivity run at 0.98. Its first temperature
refinement gives order 1.13, below the 1.5 acceptance threshold. The primary
run gives 1.91 for that refinement.

Add `../TensorSPH/src` to `PYTHONPATH` and pass `--with-sph` to compare
SPH temperature and signed contact heat at the same output times. The
explicit midpoint update uses square particle spacing, smoothing length
1.3 times the spacing, and separates normal and tangential transport on
oblique links crossing the contact. The measurement averages adjacent pairs
of physical rows, with insulated transverse walls imposed by even reflection.
SPH reports its temperature and contact-heat precision flags on every grid
and includes a 128×64 reporting grid to check the 3e-4 K and 5e-5 J/m²
targets. The four-face cell balance applies to the DG, FVM and LBM runs.

At each output time all four solvers integrate signed contact heat separately
over the lower and upper halves of the unit-depth interface. The analytic
values are opposite because the transverse factor cos(πy) integrates to
+1/π and −1/π on the respective halves. The benchmark checks both signs,
the net cancellation (1e-12 J tolerance), and the maximum error in either
half against 0.1% of its final analytic heat on the finest mesh.

Add `../TensorFEM/src` to `PYTHONPATH` and pass `--with-fem` to include
Q4 finite elements in the transverse counterflow comparison. The two halves
share physical interface coordinates with independent temperature degrees of
freedom. Matching edges use consistent contact conductance equal to edge
area divided by areal resistance. The initial sine/cosine field is projected
onto the Q4 space with the prescribed zero end temperatures. Crank–Nicolson
step heats are summed for each contact edge. Cell temperatures use the
mean of the four nodal values, which integrates the bilinear field exactly
on these rectangles. At 64×32 the maximum cell-mean temperature and
row contact heat errors are 2.13e-4 K and 1.54e-5 J/m².

Add `../TensorDEM/src` to `PYTHONPATH` and pass `--with-dem` for the fixed
rectangular thermal contact network. Each particle has the capacity of its
unit-depth cell. Axial links use both half-cell resistances plus the contact
resistance where applicable. End reservoirs have fixed zero temperature and
half-cell links. Transverse end rows are insulated. On this orthogonal grid
these chosen resistances give the same discrete conductances as the FVM
case. Both solvers are checked independently against the continuum mode.
The DEM per-link heat histories also balance storage at every free particle.
This benchmark prescribes the links and does not model evolving grain geometry.

The transient report also reconstructs the left and right Fourier fluxes
using independent three-point, one-sided temperature derivatives. It reports
both relative errors against 2.38815776 W/m² at t=0.015 s. These diagnostics
are separate from the temperature, jump and storage acceptance checks.
With 64 segments the larger absolute flux errors were 0.003730 (FEM),
0.011194 (FVM), 0.005703 (DEM), and 0.027944 W/m² (SPH).
SPH's left flux error rose from 0.001060 at 32 cells to 0.010843 W/m² at
64 cells even as the temperature converged. The extra 128-cell level
(`python examples/two_layer_transient.py --extended`) reduced left and right
SPH errors to 0.008461 and 0.015902 W/m². The measured fluxes do not
establish uniform second-order convergence of interface derivatives.

The report additionally checks contact heat transfer against the exact Fourier
flux. FEM and DEM use the jump across distinct interface nodes divided by R.
FVM uses the cell temperature difference divided by the series resistance of
both half cells and the contact. SPH counts each particle pair crossing the
internal plane once. At 128 cells the relative errors are 0.00355% (FEM),
0.00789% (FVM), 0.00556% (DEM) and 0.01254% (SPH). The contact-transfer gate
requires the relative error to decrease by a factor above three at each
refinement and to be below 0.1% at 64 cells and finer.

SPH integrates the signed pair power sampled at each explicit midpoint
stage. The same stage supplies the update and the two inward wall powers.
Each layer's change in stored heat must equal its net input within
1e-12 J/m² at every step. The maximum midpoint flux error and maximum
cumulative heat error must each drop by a factor above three on every
refinement. At 128 particles the limits are 0.003 W/m² and 2.5e-5 J/m²,
with four times those limits at 64 particles. Measured errors on the two
grids were 0.00376 and 0.000954 W/m², and 2.98e-5 and 7.33e-6 J/m²,
respectively. These fluxes are sampled at integration stages, whereas the
FEM, FVM and DEM flux histories use step endpoints.

For the SPH left gradient at 32 cells, applying the one-sided derivative to
the analytic temperatures produces a signed flux error of +0.041355 W/m².
Replacing those samples with the computed temperatures contributes
−0.042415 W/m². Their near cancellation explains the small total error at
that resolution. At 64 cells the contributions are +0.011412 and −0.022256
W/m². The native pair-transfer error instead decreases monotonically across
all four meshes.

## Convective cooling and finite contact

The steady command also runs eight FEM/FVM cases with ambient temperatures
310 and 290 K (and the reversed pair), film coefficients 12 and 3 W/(m² K),
and perfect or finite contact. With R=0.3 m² K/W and conductivities 10 and
1 W/(m K), the forward exact flux is 15.789474 W/m² and jump is 4.736842 K.
The FEM comparison uses adjacent element gradients for flux and boundary
nodes for temperature. FVM uses its boundary ledger and extrapolates the
surface temperatures from adjacent cell values.

Run `OMP_NUM_THREADS=1 python examples/two_layer_film_decay.py` for the
transient comparison. On a unit slab with a contact at x=0.5 and zero ambient
temperature perturbation, the modes sin(ax+φ) and −A sin(b(1−x)+ψ) have
a=3π/2, b=4π/3, φ=0.25 and ψ=0.4. Continuity of conductive flux sets A;
the contact resistance is the jump divided by flux. The film coefficients
a cot(φ) and 4b cot(ψ) satisfy the Robin conditions. Conductivities (1,4)
and volumetric heat capacities (1,4(b/a)²) give common decay exp(−a²t).
The comparison uses Crank–Nicolson and halves both the mesh spacing and the
time step at each refinement. At t=0.015 s and 64 cells, maximum wall
temperature errors were 2.685e-5 K (FEM) and 2.830e-5 K (FVM). Stored heat
changes are compared with the analytic integral over the two layers.

The steady film comparison includes a DEM chain with a film resistance
1/(hA) on each external link and fixed ambient reservoirs. Surface
temperatures and material-side heat fluxes come from the physical chain.
This gives twelve film cases and 72 steady cases overall.

The transient film comparison also uses lumped half-segment capacities on
the wall and contact nodes, with zero capacity at the prescribed ambient
reservoirs. It reports four resolutions per solver. At 64 segments the DEM
stored-heat change error is 1.12033e-5 J/m² against the existing absolute
limit of 1e-5. Of the signed error, +9.91130e-6 is obtained by integrating
the exact mode with the lumped capacities, and +1.29198e-6 comes from the
computed nodal temperatures. Halving the time step alone gives 1.12012e-5.
At 128 segments the error falls to 2.80181e-6 J/m². The discrete balance
between time-integrated inward film powers and nodal heat change closes
within 3e-15 J/m² at every tested resolution. All other gates pass.
The original point-sampled transient film command returns exit status 1 for the
64-segment discrepancy and still emits all results, including the failed row.


The additional `DEM_cell` case puts one capacity in each physical segment,
uses the analytic cell-average initial mode and compares with analytic
cell averages at the final time. Both ambient reservoirs have zero capacity.
Each internal link contains two half-segment resistances and any interface
resistance. This prescribed one-dimensional network has the same spatial
resistances as a cell-centred finite-volume model. The four-level film
campaign now has 16 rows, of which 15 pass. The original 64-segment nodal
DEM failure is retained. On the same mesh its separate, per-material Simpson
integral of the numerical nodal temperature change differs from the
continuum value by 1.3043e-6 J/m². Its physical nodal storage and film-power
balance are still evaluated with its own lumped capacities.

For the cell-centred network, absolute stored-heat errors are 5.1410e-5,
1.2948e-5, 3.2426e-6 and 8.1099e-7 J/m² at 16, 32, 64 and 128 segments.
This network satisfies the original limits at 64 and 128 cells. Its
time-integrated film-power discrepancy is below 3e-15 J/m² on all four
meshes. Reproduce both mappings with the same film-decay command above.

The SPH film comparison uses the slab stencil with its wall temperatures
solved from the external film laws at each stage. The steady campaign
includes both flux directions, with or without layer contact resistance:
76/76 total cases passed. For the transient film mode, inward film powers
at midpoint times are integrated independently of the particle storage.
At 64 cells the wall temperature, jump and stored-heat errors were
6.303e-5 K, 1.488e-3 K and 3.474e-6 J/m². At 128 cells they were
1.574e-5 K, 3.653e-4 K and 8.703e-7 J/m². The worst SPH heat balance
residual on the four meshes was below 9e-16 J/m².
The point-sampled film-decay report includes 20 rows. The original nodal DEM
case at 64 segments remains its only failing row (`--sampled-dem`).

The default nodal DEM initialization now projects the continuum initial
condition onto the two lumped-capacity layers independently. Adding the
constant (analytical layer heat minus sampled layer heat) divided by the
layer capacity minimizes the capacity-weighted squared perturbation under
the heat constraint. Only the initial state is projected. All final
temperatures, wall values, interface jumps and heat changes use the original
continuum references. At 64 segments the absolute heat-change error is
2.416e-6 J/m² and the maximum point-temperature error is 3.622e-4 K
(original point sampling gives 1.612e-4 K). The 128-segment heat-change
error is 6.085e-7 J/m². All 20 rows pass the default campaign. Reproduce
with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python examples/two_layer_film_decay.py`.

## Transversely varying wall flux in a cooling square

Run `OMP_NUM_THREADS=1 python examples/spatial_film_decay.py` for a separate
homogeneous unit square (unit conductivity and volumetric capacity, unit
thickness). Both x walls exchange heat with zero ambient perturbation at
h=2 tan(1). The exact field is cos(2(x−1/2)) multiplied by
exp(−4t)+0.5 cos(2πy) exp(−(4+4π²)t). The transverse cosine satisfies both
the periodic SPH y boundary and the insulated FVM y boundary.
The nonzero mean gives a separate analytic integral of stored heat change.
Maximum local wall flux errors at t=0.02 s were 0.005097, 0.001286 and
0.0003223 W/m² for FVM and 0.02246, 0.01184 and 0.006056 W/m² for SPH
at 16, 32 and 64 cells per side. The SPH flux uses the wall-row ghost-pair
powers; FVM uses its half-cell surface temperature and the film law.

The spatial film study also runs Q4 FEM with consistent capacity, linear
edge convection and Crank–Nicolson integration. The CPU solve uses sparse
assembly and SciPy sparse LU. For FEM the temperature comparison is at
nodes; wall comparisons are at edge midpoints. Integrating the two linear
wall traces along each edge and averaging in time gives the inward heat.
The stored heat is evaluated independently with the consistent capacity
matrix. With `--extended` the four levels span 16 to 128 elements per side,
up to 16,641 FEM nodes. The largest FEM discrete heat balance residual was
2.55e-14 J.

The report also reconstructs inward Fourier flux using three columns on
each side (one-sided second-order derivatives). On the 128 grid, maximum
film-law flux errors were 1.664e-4 (FEM), 8.061e-5 (FVM) and 3.059e-3
(SPH) W/m². Gradient flux errors at the same locations were 2.583e-4,
4.742e-4 and 5.740e-3 W/m², respectively. All decreased across both
standard and extended meshes. Reproduce with
`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python examples/spatial_film_decay.py --extended`.

### Grid-aligned anisotropic cooling

Run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python examples/spatial_film_decay.py --anisotropic --extended`
for FEM and FVM with conductivity components 2 and 0.5 W/(m K) along x
and y and unit volumetric heat capacity. The two analytical modes decay
at rates 8 and 8 + 2π² per second. The x-wall film coefficient is
4 tan(1) W/(m² K). Each refinement must achieve temperature order ≥1.9.
On the 128 grid the temperature errors were 2.674e-5 K (FEM) and
2.677e-5 K (FVM). Independently reconstructed Fourier flux errors were
5.158e-4 and 9.337e-4 W/m², below the 1e-3 W/m² acceptance limit.

### Signed heat supplied by fixed-temperature walls

Run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python examples/asymmetric_slab_heat.py`.
This separate homogeneous unit slab uses zero wall temperatures, unit material
properties and the initial perturbation sin(πx) + 0.8 sin(2πx). Each mode
decays by exp(−k²t). Its time-integrated Fourier flux toward +x is
A expm1(−k²t) cos(kx)/k. Inward heat uses this sign at the left wall and
the opposite sign at the right. The right-wall cumulative heat input changes
from +0.00679407 J/m² at 0.03 s to −0.05187142 J/m² at 0.08 s.

The temperature comparison uses the same analytic cell averages for each
solver. DG uses the quadratic modal constant coefficient, FEM integrates
the linear shape functions and FVM uses cell values. The initial condition
is projected into each space. FEM uses the consistent-mass L2 projection;
pointwise nodal initialization gave a 64-cell temperature error of 5.710e-4 K
at 0.03 s, versus 2.646e-4 K with projection. At each wall the heat is
obtained from integrated SIPG flux, integrated FEM constrained-node reactions
or FVM half-cell conduction, respectively. The two times and four grid
levels give 24 passing comparisons. The worst absolute discrete heat balance
residual was 5.30e-13 J/m² or less. JSON output records each solver revision
and the exact source-file hashes.

SPH also runs in the same campaign, bringing the total to 32 comparisons.
A transverse periodic row with unit thickness represents the uniform slab.
The explicit midpoint integrator advances cell-average initial temperatures,
integrates ghost-pair powers at its midpoint and divides by the row's wall
area. Rate and power use the same second-moment calibration. On 64 particles
the maximum wall heat errors at 0.03 and 0.08 s were 8.444e-5 and
6.053e-5 J/m². Halving the time step changed the final temperatures by
at most 8.891e-8 K across the two runs.

At the right wall the instantaneous inward power crosses zero at
ln(1.6)/(3π²) = 0.01587377 s. Cumulative inward heat returns to zero
later, at 0.03738919 s, the positive root of
expm1(−π²t) − 0.4 expm1(−4π²t) = 0. The campaign interpolates the two
crossings independently from FVM face-power histories and SPH midpoint
ghost-pair powers. At 64 cells the timing errors for power and cumulative
heat were 4.39e-6 and 1.78e-5 s (FVM), and 7.30e-6 and 2.94e-5 s (SPH).
The longer run checks both errors against 5e-5 s.

### Periodically heated wall

Run `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python examples/periodic_wall_heat.py`.
On a unit slab with unit properties, the left wall oscillates as cos(ωt),
the right wall is held at zero and the period is 0.08 s. The initial field
is sampled from the continuum periodic solution. With λ=√(iω), the
temperature phasor is sinh(λ(1−x))/sinh(λ), and the two inward heat-flux
phasors are λ coth(λ) and −λ/sinh(λ). Compare complex cell averages and
wall fluxes integrated against exp(−iωt) over a full cycle. FEM uses its
interval reaction heats, FVM its per-face endpoint powers and SPH its
midpoint particle powers. The cycle heat balance compares measured supply
with the actual discrete storage change.

The 16, 32, 64 and 128 cell ladder checks convergence separately from the
absolute targets (0.003 K, 0.08 W/m², 0.5 degrees at the driven wall).
At 64 cells FVM and SPH have complex temperature errors of 0.003015 and
0.004120 K. At 128 cells all three methods meet every target. Maximum
temperature errors are 0.000776 K (FVM), 0.000385 K (FEM) and 0.001061 K
(SPH). Driven-wall phase errors are 0.0308°, 0.0114° and 0.0372° respectively.

### Periodic heating through an imperfect material interface

Run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python examples/periodic_contact_heat.py`.
The two half-slabs have (k,C)=(1,1) and (4,2), a unit cross section and a
one-second period. Left and right wall temperature amplitudes are 1 and 0 K.
The continuum calculation propagates the temperature and rightward flux
backward through each homogeneous layer with wave number sqrt(iωC/k);
at the interface the temperature jump is R times the common flux. Initial
fields are taken from this periodic state. The benchmark compares complex
cell averages, wall powers, contact jumps and interface fluxes. FVM
independently extrapolates its jump from three cell averages on each side.
A left-layer storage audit uses the measured wall input and contact transfer.

At 128 cells across the slab and R=0.15 or 0.6 m² K/W, worst interface
flux errors were 2.84e-5 (FVM) and 1.49e-5 (FEM) W/m². Four resolutions
per resistance and solver passed the convergence and balance gates.

TensorDEM also solves the fixed, cell-centred contact network directly at the
driving frequency. Each cell stores C*dx and each link contains its adjacent
half-cell resistances plus the specified contact resistance. The independent
reference remains the continuum transfer solution. The DEM balance compares
iω times the stored heat phasor of the left layer with net complex input power.
The expanded campaign passes 24/24 cases. At 128 cells the maximum DEM
contact-flux error over both resistances was 3.018e-5 W/m² and its largest
left-layer balance residual was 1.83e-13 W/m².

The direct complex FEM solve advances no time steps. It uses the assembled
conductivity and consistent capacity, enforcing complex prescribed nodal
temperatures in (K+iωC)T=f. At 128 cells, across both resistances, its
maximum interface-flux error was 1.579e-5 W/m², its interface phase error
was below 0.000288 degrees and its left-layer complex power imbalance was
below 9.31e-13 W/m². All four solution paths pass on all eight configurations.

### Anisotropic harmonic square

Run `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python examples/harmonic_square.py`.
The unit square has principal conductivities (2, 0.5), volumetric capacity
3, angular frequency 2π, and insulated horizontal walls. The west wall is
driven by cos(b y), with b=0 or π, and the east wall is held at zero. The
continuum phasor is cos(b y) sinh(λ(1−x))/sinh(λ), with
λ²=(0.5 b² + 3 iω)/2. FVM compares cell and boundary-face averages;
Q4 FEM compares nodal temperatures and local hat-weighted wall loads.
The uniform mode checks net storage, while the transverse cosine tests
opposing signed wall fluxes. All 16 comparisons pass. At 128 cells per
direction the largest wall flux error over the two modes was 4.59e-4 W/m²
for FVM and 2.84e-4 W/m² for FEM.

FVM also reports the signed power through every internal face and checks it
against each cell's complex storage rate. Since refinement moves the first
interior face toward the driven wall, the rate check uses a fixed normal
coordinate interval [1/16,15/16] for each flux component. The absolute
error check includes all interior faces. At 128 cells per side the worst
interior error over both modes was 4.49e-4 W/m² and the maximum cell
balance residual was below 5.80e-15 W. Over all interior faces the first
refinement reduced the errors by factors 3.66 and 3.59 for modes 0 and 1.

The periodic contact campaign now includes direct harmonic FVM. Its oriented
contact-face power feeds an independent left-layer storage audit. The worst
128-cell interface flux error over the two resistances was 3.018e-5 W/m²,
with phase error below 0.00112 degrees. This cell-centred FVM mapping and
the prescribed DEM network use the same discrete resistances and capacities;
both are tested against the continuum. All 40 campaign rows passed.

The harmonic FEM contact rows additionally reconstruct the Fourier flux from
the temperature gradients on either side. Each extrapolation uses two element
centers belonging to the same material. At 128 cells, the largest errors
over the two contact resistances were 1.62e-4 W/m² on the left and 8.35e-5
W/m² on the right. The largest disagreement between those independent
reconstructions was 7.90e-5 W/m². Both one-sided errors are checked against
the continuum transfer solution at every refinement.

### Harmonic cylindrical contact

Run `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python examples/harmonic_annular_contact.py`.
The bore, contact and exterior radii are 0.25, 0.6 and 1 m. The material
pairs (k,C) are (2,1) and (1.3,2.5); the contact resistance is 0.15 m² K/W
and the frequency is 1 Hz. Independent modified Bessel functions I_m and K_m
satisfy the continuum equation in each layer. Four complex coefficients are
fixed by the two wall temperatures, continuous radial flux and the resistive
temperature jump. The Robin run derives the driving ambient from these
analytic temperatures and fluxes.

FVM uses exact annular volumes and logarithmic half-cell resistances. FEM
uses two polygonal Q4 rings with paired contact nodes. For azimuthal mode 2
the reported heat rate is the radial flux amplitude times 2πr; its integral
around the circumference is zero. The benchmark reports angular amplitudes
as well as a layer storage audit. For FEM the full-circumference audit tests
nonzero net storage in mode zero.

On the linear mesh the mode-two film FVM temperature error fell from
8.248e-4 K to 2.471e-4 K at 16→32 cells per layer, a 3.34-fold reduction
against the 3.5-fold rate gate. At 64 cells the reduction reached 3.67.
Running with `--baseline --lumped-source --cell-location midpoint` retains this failed row and returns exit status 1. It extends
both mode-two FVM runs to 128 cells on that mesh. Absolute targets from
64 cells are 3e-4 K for temperature, 0.008 W/m for rate and 2e-5 K for jump.


The default campaign now places FVM unknowns at the volume-weighted radial
centroid ∫r²dr/∫rdr. It evaluates the Bessel temperature at that radius
and recalculates the cylindrical half-cell resistances. In the linear mesh
mode-two film case, the 32-cell temperature error falls from 2.471e-4 to
1.183e-4 K. The rate error at that resolution increases from 0.00751 to
0.00916 W/m. The minimum reduction across the three errors is 3.975,
meeting the existing 3.5 gate. All 62 original comparisons pass with the
centroid option. The solver API still defaults to the arithmetic midpoint.


Run with `--baseline` for the original temperature and film comparisons.
The expanded default also prescribes the two exact inward wall flux phasors
and measures the resulting contact transfer and temperature field. At 64
linear cells per layer the mode-two jump error for this new case is
2.1343e-5 K versus the 2e-5 K target. Refinement to 128 cells lowers it
to 5.3372e-6 K. The `--lumped-source` run passes 82/83 and returns status 1 for the
retained 64-cell miss. All 62 baseline cases pass with volume centroids.


The default now integrates the effect of net volumetric heating in each
half-cell temperature drop. A constant net density g gives
Q(r) = Q(face) + πg(r² − r_face²); integrating Fourier's law from the
face to the representative cell radius accounts for this variation. The two
half-cell relations share a single power at each contact. Net heating
includes the source, harmonic storage and angular conduction and is solved
implicitly. At 64 linear cells per layer the two-flux mode-two jump error
falls to 7.5681e-6 K and the rate error to 1.9021e-4 W/m. Temperature
error increases from 7.818e-5 to 1.954e-4 K, within the same 3e-4 K
limit. All 83 rows pass. Use `--lumped-source` for the previous closure.

### Two prescribed fluxes in a steady annulus

Run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python examples/steady_annular_flux.py`.
The analytic field combines log(r/b) and a phase-shifted angular harmonic
of order two in a two-material annulus. Both walls prescribe inward flux;
their circumferential integrals sum to zero. FVM fixes the volume-weighted
mean temperature of its constant angular mode, using the analytic continuum
mean. Circular BEM fixes the corresponding mean bore temperature. Both
compare directly with the common analytic field. On 64 radial cells per
layer the FVM probe temperature and interface modal flux errors are
1.29e-5 K and 5.26e-6 W/m². The 128-panel circular Fourier map resolves
these angular modes to roundoff.

The signed-heat slab campaign also uses TensorLBM's D2Q5 BGK transport,
with cell-average initial data and stationary halfway anti-bounce-back
walls. Unit physical diffusivity sets dt=(τ−0.5)dx²/3. Each step measures
incoming minus outgoing populations at each wall and multiplies by dx to
obtain heat per unit wall area. On the 64-cell lattice the right wall's
power and cumulative heat reversal times differ from the analytic values
by 5.73e-6 and 9.27e-7 s respectively. All five solvers pass on the four
resolutions and two end times (40 comparisons).

The anisotropic harmonic square also runs TensorLBM's stationary D2Q5
frequency response. Axis relaxation times 0.9 and 0.6 give the prescribed
four-to-one conductivity ratio. Even continuation in y enforces insulated
horizontal walls. Local midpoint face transfers balance the complex change
between successive lattice states, with time derivative factor
2i sin(ωdt/2)/dt. The fields and individual face powers are compared with
the same continuum cell and face averages used for FVM. All 24 comparisons
pass. The largest 128-cell LBM temperature, wall flux and interior flux
errors over the two modes were 2.032e-5 K, 1.754e-4 W/m² and 2.396e-4 W/m².

### Internal section heat reversal in a homogeneous plate

Run `python examples/fvm_sph_section_reversal.py` from TensorPhysics with sibling
TensorFVM and TensorSPH checkouts, or supply their paths via `--fvm-root` and
`--sph-root`. The command runs both solver benchmarks using the current Python
interpreter (NumPy, SciPy and PyTorch required) and emits a JSON comparison.
The unit plate has fixed temperatures at its west and east walls and periodic
transverse boundaries. At three eighths of its length the width-integrated
power changes from leftward to rightward. Each directional heat is a positive
magnitude in joules. The report compares both magnitudes to the analytic
integral on three grids and records the time-step counts and source revisions.
FVM reports the maximum subdomain balance residual over time, while SPH reports
the residual at the final time.

Run `python examples/fvm_sph_section_reversal.py --fem-root` to include the
sibling TensorFEM checkout, or give its path after the flag. Q4 uses adiabatic
transverse walls. The chosen cosine mode satisfies those walls and the periodic
conditions used by FVM and SPH. The report includes each pair's directional
heat differences, the FEM and FVM reversal times, and the FEM cumulative heat
mismatch between the two weak-form section traces.

Add `--dem-root` to run the fixed TensorDEM particle lattice using the sibling
checkout, or pass its path. On this square grid the prescribed conductances,
capacities and time steps match the finite-volume discretization. The runner
compares their two directional heats on every grid and checks the particle
network's left-subdomain storage budget and section heat against the signed
link totals. The shared continuum solution provides the accuracy reference.

Add `--dg-root` to include the TensorDG quadratic SIPG solve. Its two-stage
SDIRK time integrator supplies the interval-mean numerical face power. Within
each interval an affine power with that mean and the computed endpoint power
estimates directional heat and the reversal time. As for Q4, the transverse
cosine satisfies the solver's adiabatic boundary conditions.

Add `--lbm-root` to include periodic-y D3Q7 with fixed half-way temperature
walls. The runner compares the directional totals of native streaming-step
heat against the continuum integral and reports the lattice step count,
relaxation time and subdomain storage residual. To run all six with sibling
checkouts, use
`python examples/fvm_sph_section_reversal.py --fem-root --dem-root --dg-root --lbm-root`.

### Two reversals at the same section

Run `python examples/fvm_lbm_double_section_reversal.py` with sibling TensorFVM
and TensorLBM checkouts, or supply `--fvm-root` and `--lbm-root`. Two axial
modes place analytical zeros at 3 and 15 ms. The command advances both solvers
to 25 ms, compares all three signed energies to independent quadrature of the
width-integrated power, and reports differences on 16, 32 and 64 cells per axis.
Positive energy crosses toward increasing x.

Add `--sph-root` to include TensorSPH. Pairwise heat and timing differences
use the three common grids. The report also gives the 128-cell SPH refinement.
The same finest-grid tolerances apply to each solver (40 µJ for the largest
of the three interval errors and 20 µs for the largest reversal-time error).

Add `--dem-root` to include the fixed square particle network. Its link
resistances, capacities and time steps match the finite-volume discretization
in this case. Each grid checks the three interval energies and both reversal
times against FVM and checks the sum of the interval energies against the
integrated link heat. To include all four solvers, run
`python examples/fvm_lbm_double_section_reversal.py --sph-root --dem-root`.

Add `--dg-root` to include quadratic SIPG in the double-reversal test. The
SDIRK2 mean face power and its endpoint value determine the two partial
heats during each crossing step. The transverse cosine satisfies the
adiabatic transverse walls used by DG and the periodic conditions used by the
other solvers. The JSON report includes the DG split-step energy residual.

For all six solvers use
`python examples/fvm_lbm_double_section_reversal.py --sph-root --dem-root --dg-root --fem-root`.
Q4 reconstructs section power from four adjacent element columns on the
uniform mesh. The nodal weak form independently checks energy transfer and
storage in each subdomain. The transverse cosine satisfies Q4's adiabatic
walls. FEM and SPH also report their 128-cell refinements.

### Contact jumps below the spacing of absolute temperatures

Run `python examples/fvm_sph_contact_jumps.py` with sibling TensorFVM and
TensorSPH checkouts, or specify their paths with `--fvm-root` and
`--sph-root`. Three layers occupy 0.25, 0.5 and 0.25 m. Either interface
can carry a resistance of 1e-15 m² K/W alongside a perfect or finite contact.
The two wall drives reverse the sign of the heat flux at a 300 K datum.
For each section the reference is the imposed wall difference divided by
the total series resistance, multiplied by the local contact resistance.
All four transverse rows are checked. The solution is uniform across the
width, satisfying both the FVM insulated and SPH periodic side conditions.

Add `--dem-root` to compare the two fields with a fixed four-row TensorDEM
network. Each axial link includes the two half-cell resistances and the
contact resistance over the row area. Only the latter contributes to the
reported contact drop. The JSON includes the maximum DEM–FVM and DEM–SPH
differences over rows at each material interface.
