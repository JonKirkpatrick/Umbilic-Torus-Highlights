import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import cumulative_trapezoid
from shapely.geometry import LineString

"""
    This method generates the centerline of a developed torus knot.
    R: Major radius of the torus
    r: Minor radius of the torus
    p: Number of times the knot winds around the minor axis of the torus
    q: Number of times the knot winds around the major axis of the torus

    Optionally:
    starting_theta: Starting angle for the parameterization (default 0)
    ending_theta: Ending angle for the parameterization (default 2*q*pi)
    n_pts: Number of points to generate along the curve (default 1000*p*q)

    It returns the theta values and the corresponding x, y coordinates of the centerline.
"""
def generate_centerline(R, r, p, q, starting_theta=None, ending_theta=None, n_pts=None):

    if starting_theta is None:
        starting_theta = 0.0
    if ending_theta is None:
        ending_theta = 2*q*np.pi
    if n_pts is None:
        n_pts = 1000*p*q

    theta = np.linspace(starting_theta, ending_theta, n_pts)
    k = p / q

    Ra = R + r*np.cos(k*theta)
    V = np.sqrt(Ra**2 + (k*r)**2)

    A = -(Ra + k*r*np.arctan(Ra/(k*r))) / (k*r)
    A -= A[0]

    x = cumulative_trapezoid(V*np.cos(A), theta, initial=0)
    y = cumulative_trapezoid(V*np.sin(A), theta, initial=0)

    return theta, x, y

"""
    This method checks if the curve defined by (x, y) is self-intersecting.
    It uses the Shapely library to create a LineString and checks if it is simple (i.e., has no self-intersections).
"""
def check_self_intersection(x, y):
    line = LineString(zip(x, y))
    return line.is_simple

"""
    This method checks if a given point is an endpoint of the curve defined by (x, y).
    It uses a tolerance to account for floating-point precision issues.
"""
def is_endpoint(point, x, y, tol=1e-9):
    return (
        abs(point.x - x[0]) < tol and abs(point.y - y[0]) < tol
    ) or (
        abs(point.x - x[-1]) < tol and abs(point.y - y[-1]) < tol
    )

"""
    This method partitions the curve into pieces where y is monotone.
    It treats very small changes in y as zero to avoid numerical issues.
    It returns a list of pieces, where each piece is a tuple of (x_piece, y_piece, theta_piece).
"""
def partition_monotone_y(x, y, theta, tol=1e-12):
    y = np.asarray(y)
    dy = np.diff(y)

    # treat very small values as zero
    dy[np.abs(dy) < tol] = 0.0

    signs = np.sign(dy)

    # propagate nonzero sign forward over zeros
    for i in range(1, len(signs)):
        if signs[i] == 0:
            signs[i] = signs[i-1]

    # find where sign changes
    split_indices = [0]
    for i in range(1, len(signs)):
        if signs[i] != signs[i-1]:
            split_indices.append(i)

    split_indices.append(len(y)-1)

    # build pieces
    pieces = []
    for i in range(len(split_indices)-1):
        a = split_indices[i]
        b = split_indices[i+1] + 1
        pieces.append((x[a:b], y[a:b], theta[a:b]))

    return pieces

"""
    This method finds the self-intersection points of the curve defined by (x, y) using the monotone partitioning.
    It checks for intersections between pieces that have overlapping y-ranges and collects the intersection points along
    with their corresponding theta values.  We only count one instance of each intersection, that is, we ignore the
    second theta value that corresponds to the same intersection point.
"""
def find_self_intersections_monotone(x, y, theta):
    pieces = partition_monotone_y(x, y, theta)
    intersections = []

    ranges = []
    for _, py, _ in pieces:
        ranges.append((min(py), max(py)))

    for i in range(len(pieces)):
        xi, yi, ti = pieces[i] # Get theta for piece i
        seg_i = LineString(zip(xi, yi))

        for j in range(i+1, len(pieces)):
            # Y-range pruning
            if ranges[i][1] < ranges[j][0] or ranges[j][1] < ranges[i][0]:
                continue

            xj, yj, tj = pieces[j] # Get theta for piece j
            seg_j = LineString(zip(xj, yj))

            if seg_i.intersects(seg_j):
                geom = seg_i.intersection(seg_j)

                # Standardize geometry to a list of points
                pts = []
                if geom.geom_type == "Point":
                    pts = [geom]
                elif geom.geom_type == "MultiPoint":
                    pts = list(geom.geoms)
                elif geom.geom_type == "GeometryCollection":
                    pts = [g for g in geom.geoms if g.geom_type == "Point"]

                for pt in pts:
                    # Skip endpoints to avoid false positives at piece boundaries
                    if is_endpoint(pt, xi, yi) or is_endpoint(pt, xj, yj):
                        continue
                    
                    # Find theta1 from the first piece
                    dist_i = (xi - pt.x)**2 + (yi - pt.y)**2
                    t1 = ti[np.argmin(dist_i)]
                    
                    # Find theta2 from the second piece
                    dist_j = (xj - pt.x)**2 + (yj - pt.y)**2
                    t2 = tj[np.argmin(dist_j)]
                    
                    # Store as (theta_low, theta_high, x, y)
                    t_start, t_end = sorted([t1, t2])
                    intersections.append((t_start, t_end, pt.x, pt.y))
                    
    return intersections

"""
    This is the main test code that generates a torus knot centerline, 
    checks for self-intersections, finds the optimal starting theta to 
    minimize intersections, and visualizes the results.  In a more
    developed version, it will likely take a more sensible approach.  This
    is just a quick test to see if the pieces are working together.
"""
R=5 
r=0.6816
p=1
q=3
theta_start = 8*np.pi
theta_end = 11*np.pi
theta, x, y = generate_centerline(R, r, p, q, theta_start, theta_end)
embedded = check_self_intersection(x, y)
intersections = None
print("Is the curve embedded?", embedded)
if not embedded:
    intersections = find_self_intersections_monotone(x, y, theta)
    print("Number of intersections:", len(intersections))
    print("Intersections:", intersections)

plt.figure(figsize=(6, 6))
plt.plot(x, y)

# Mark points at each increment of 2π in theta
two_pi_marks = np.arange(theta_start, theta_end + 1e-9, 2*np.pi)

# Interpolate x and y at those theta values
x_marks = np.interp(two_pi_marks, theta, x)
y_marks = np.interp(two_pi_marks, theta, y)

# Plot markers
plt.scatter(x_marks, y_marks, marker='s', s=80)

if intersections:
    _, _, ix, iy = zip(*intersections)
    plt.scatter(ix, iy, marker='o', s=60)

plt.gca().set_aspect('equal', adjustable='box')
plt.title("Developed Torus Knot Centerline")
plt.show()