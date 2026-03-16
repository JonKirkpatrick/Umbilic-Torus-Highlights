import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass
from scipy.integrate import quad
from scipy.optimize import brentq
from shapely.geometry import LineString
import svgwrite

@dataclass
class PlanarPath:
    theta: np.ndarray
    x: np.ndarray
    y: np.ndarray
    A: np.ndarray

@dataclass
class Band:
    s_plus: np.ndarray
    s_minus: np.ndarray
    delta_plus: np.ndarray
    delta_minus: np.ndarray
    left_x: np.ndarray
    left_y: np.ndarray
    right_x: np.ndarray
    right_y: np.ndarray

@dataclass
class Spine:
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray

@dataclass
class StitchGuide:
    inset: float
    count: int

@dataclass
class BandWindow:
    theta: np.ndarray
    spine_x: np.ndarray
    spine_y: np.ndarray
    left_x: np.ndarray
    left_y: np.ndarray
    right_x: np.ndarray
    right_y: np.ndarray

    stitch_left_theta: np.ndarray | None = None
    stitch_left_x: np.ndarray | None = None
    stitch_left_y: np.ndarray | None = None
    stitch_right_theta: np.ndarray | None = None
    stitch_right_x: np.ndarray | None = None
    stitch_right_y: np.ndarray | None = None

class PlanarNet:
    def __init__(self, p, q, R, r):
        self.p = p
        self.q = q
        self.R = R
        self.r = r
        self.m = self.calculate_modular_step(p, q)
        
        self.length = self.calculate_total_length()
        self.n_pts = int(self.length * 25)
        
        self.principal_path = self.generate_path()
        s_minus, s_plus, delta_minus, delta_plus = self.solve_inner_outer()
        self.band = self.sweep_ruling(s_minus, s_plus, delta_minus, delta_plus)

        self.delta_vector = np.array([
            self.principal_path.x[-1] - self.principal_path.x[0],
            self.principal_path.y[-1] - self.principal_path.y[0]
        ])

        self.max_theta = self.principal_path.theta[-1]

    def get_position_at(self, theta):
        n_periods = int(np.floor(theta / self.max_theta))
        residual_theta = theta % self.max_theta
        
        base_x = np.interp(residual_theta, self.principal_path.theta, self.principal_path.x)
        base_y = np.interp(residual_theta, self.principal_path.theta, self.principal_path.y)
        
        final_x = base_x + n_periods * self.delta_vector[0]
        final_y = base_y + n_periods * self.delta_vector[1]
        
        return np.array([final_x, final_y])

    def calculate_modular_step(self, p, q):
        for m in range(1, q):
            if (m * p) % q == 1:
                return m
        return 1

    def torus_spine_at(self, theta):
        k = self.p / self.q
        Ra = self.R + self.r * np.cos(k * theta)
        return np.array([
            Ra * np.cos(theta),
            Ra * np.sin(theta),
            self.r * np.sin(k * theta)
        ])

    def solve_inner_outer(self):
        s_minus_list = []
        s_plus_list = []
        delta_plus_list = []
        delta_minus_list = []
        
        for t in self.principal_path.theta:
            def g_plus(delta):
                P1 = self.torus_spine_at(t)
                B1 = self.ruling_direction(t)
                P2 = self.torus_spine_at(t + delta)
                B2 = self.ruling_direction(t + delta)
                return np.dot(P2 - P1, np.cross(B1, B2))

            def g_minus(delta):
                P1 = self.torus_spine_at(t)
                B1 = self.ruling_direction(t)
                P2 = self.torus_spine_at(t + delta)
                B2 = self.ruling_direction(t + delta)
                return np.dot(P2 - P1, np.cross(B1, B2))

            delta_plus = brentq(g_plus, self.m*2*np.pi - 0.5, self.m*2*np.pi + 0.5)
            delta_minus = brentq(g_minus, -self.m*2*np.pi - 0.5, -self.m*2*np.pi + 0.5)

            P1 = self.torus_spine_at(t)
            B1 = self.ruling_direction(t)

            Pp = self.torus_spine_at(t + delta_plus)
            Bp = self.ruling_direction(t + delta_plus)
            s_plus = np.linalg.lstsq(np.column_stack((B1, Bp)), Pp - P1, rcond=None)[0][0]

            Pm = self.torus_spine_at(t + delta_minus)
            Bm = self.ruling_direction(t + delta_minus)
            s_minus = np.linalg.lstsq(np.column_stack((B1, Bm)), Pm - P1, rcond=None)[0][0]
            
            s_minus_list.append(s_minus)
            s_plus_list.append(s_plus)
            delta_plus_list.append(delta_plus)
            delta_minus_list.append(delta_minus)

        return np.array(s_minus_list), np.array(s_plus_list), np.array(delta_minus_list), np.array(delta_plus_list)

    def generate_path(self):
        k = self.p / self.q
        theta_eval = np.linspace(0.0, 2 * self.q * np.pi, self.n_pts)
        
        # Pre-calculate constants for the heading A
        Ra0 = self.R + self.r
        A0 = -(Ra0 + k*self.r*np.arctan(Ra0/(k*self.r))) / (k*self.r)

        def get_velocity_components(t):
            Ra = self.R + self.r * np.cos(k * t)
            V = np.sqrt(Ra**2 + (k * self.r)**2)
            
            # Heading A(t)
            angle_A = -(Ra + k*self.r*np.arctan(Ra/(k*self.r))) / (k*self.r)
            angle_A -= A0
            
            dx = V * np.cos(angle_A)
            dy = V * np.sin(angle_A)
            return dx, dy

        # Integrate dx and dy separately for every theta in our linspace
        # This ensures x and y are strictly tied to the analytical speed and heading
        x_coords = []
        y_coords = []
        
        for t in theta_eval:
            if t == 0:
                x_coords.append(0.0)
                y_coords.append(0.0)
                continue
            
            # quad returns (integral_value, estimated_error)
            ix, _ = quad(lambda tau: get_velocity_components(tau)[0], 0, t, epsabs=1e-12, epsrel=1e-12)
            iy, _ = quad(lambda tau: get_velocity_components(tau)[1], 0, t, epsabs=1e-12, epsrel=1e-12)
            
            x_coords.append(ix)
            y_coords.append(iy)

        # Re-calculate A_arr for the PlanarPath object
        Ra_arr = self.R + self.r * np.cos(k * theta_eval)
        A_arr = -(Ra_arr + k*self.r*np.arctan(Ra_arr/(k*self.r))) / (k*self.r)
        A_arr -= A0

        return PlanarPath(
            theta=theta_eval, 
            x=np.array(x_coords), 
            y=np.array(y_coords), 
            A=A_arr
        )

    def check_self_intersection(self):
        line = LineString(zip(self.principal_path.x, self.principal_path.y))
        return line.is_simple
    
    def is_endpoint(self, point, tol=1e-9):
        return (
            abs(point.x - self.principal_path.x[0]) < tol and abs(point.y - self.principal_path.y[0]) < tol
        ) or (
            abs(point.x - self.principal_path.x[-1]) < tol and abs(point.y - self.principal_path.y[-1]) < tol
        )

    def partition_monotone_y(self, tol=1e-12):
        y = np.asarray(self.principal_path.y)
        dy = np.diff(y)

        dy[np.abs(dy) < tol] = 0.0

        signs = np.sign(dy)

        for i in range(1, len(signs)):
            if signs[i] == 0:
                signs[i] = signs[i-1]

        split_indices = [0]
        for i in range(1, len(signs)):
            if signs[i] != signs[i-1]:
                split_indices.append(i)

        split_indices.append(len(y)-1)

        pieces = []
        for i in range(len(split_indices)-1):
            a = split_indices[i]
            b = split_indices[i+1] + 1
            pieces.append((self.principal_path.x[a:b], y[a:b], self.principal_path.theta[a:b]))

        return pieces

    def find_self_intersections_monotone(self):
        pieces = self.partition_monotone_y()
        intersections = []

        ranges = []
        for _, py, _ in pieces:
            ranges.append((min(py), max(py)))

        for i in range(len(pieces)):
            xi, yi, ti = pieces[i]
            seg_i = LineString(zip(xi, yi))

            for j in range(i+1, len(pieces)):
                # Y-range pruning
                if ranges[i][1] < ranges[j][0] or ranges[j][1] < ranges[i][0]:
                    continue

                xj, yj, tj = pieces[j]
                seg_j = LineString(zip(xj, yj))

                if seg_i.intersects(seg_j):
                    geom = seg_i.intersection(seg_j)

                    pts = []
                    if geom.geom_type == "Point":
                        pts = [geom]
                    elif geom.geom_type == "MultiPoint":
                        pts = list(geom.geoms)
                    elif geom.geom_type == "GeometryCollection":
                        pts = [g for g in geom.geoms if g.geom_type == "Point"]

                    for pt in pts:
                        if self.is_endpoint(pt, xi, yi) or self.is_endpoint(pt, xj, yj):
                            continue
                        
                        dist_i = (xi - pt.x)**2 + (yi - pt.y)**2
                        t1 = ti[np.argmin(dist_i)]
                        
                        dist_j = (xj - pt.x)**2 + (yj - pt.y)**2
                        t2 = tj[np.argmin(dist_j)]
                        
                        t_start, t_end = sorted([t1, t2])
                        intersections.append((t_start, t_end, pt.x, pt.y))
        return intersections

    def calculate_total_length(self):
        k = self.p / self.q
        def speed(theta):
            Ra = self.R + self.r * np.cos(k * theta)
            return np.sqrt(Ra**2 + (k * self.r)**2)
        length, _ = quad(speed, 0, 2 * self.q * np.pi)
        return length
    
    def get_window_length(self, theta_start, theta_end):
        """Calculates the arc-length of the spine between two theta values."""
        k = self.p / self.q
        def speed(theta):
            Ra = self.R + self.r * np.cos(k * theta)
            return np.sqrt(Ra**2 + (k * self.r)**2)
        
        length, _ = quad(speed, theta_start, theta_end)
        return length
    
    def ruling_direction(self, theta):
        k = self.p / self.q

        Ra = self.R + self.r * np.cos(k * theta)

        dfx = -k*self.r*np.sin(k*theta)*np.cos(theta) - Ra*np.sin(theta)
        dfy = -k*self.r*np.sin(k*theta)*np.sin(theta) + Ra*np.cos(theta)
        dfz =  k*self.r*np.cos(k*theta)

        v = np.array([dfx, dfy, dfz])

        T = v / np.linalg.norm(v)

        nx = (Ra - self.R) * np.cos(theta) / self.r
        ny = (Ra - self.R) * np.sin(theta) / self.r
        nz = np.sin(k * theta)

        n = np.array([nx, ny, nz])
        n = n / np.linalg.norm(n)

        B = np.cross(T, n)
        B /= np.linalg.norm(B)

        return B

    def sweep_ruling(self, s_minus_arr, s_plus_arr, delta_minus_arr, delta_plus_arr):
        nx = -np.sin(self.principal_path.A)
        ny = np.cos(self.principal_path.A)
        
        x_left = self.principal_path.x + (s_minus_arr) * nx
        y_left = self.principal_path.y + (s_minus_arr) * ny
        x_right = self.principal_path.x + (s_plus_arr) * nx
        y_right = self.principal_path.y + (s_plus_arr) * ny

        return Band(
            s_plus = s_plus_arr,
            s_minus = s_minus_arr,
            delta_plus = delta_plus_arr,
            delta_minus = delta_minus_arr,
            left_x = x_left,
            left_y = y_left,
            right_x = x_right,
            right_y = y_right
        )
    
    def build_window(self, theta_start, theta_end):
        if theta_end <= theta_start:
            raise ValueError("theta_end must be greater than theta_start")

        T = self.max_theta
        dv = self.delta_vector
        base_theta = self.principal_path.theta

        n_start = int(np.floor(theta_start / T))
        n_end   = int(np.floor(theta_end   / T))

        res_start = theta_start % T
        res_end   = theta_end   % T

        i_start = np.searchsorted(base_theta, res_start)
        i_end   = np.searchsorted(base_theta, res_end)

        def slice_tile(i0, i1, tile_index, skip_first=False):
            shift = dv * tile_index

            sl = slice(i0, i1)
            
            spine_x = self.principal_path.x[sl] + shift[0]
            spine_y = self.principal_path.y[sl] + shift[1]
            left_x  = self.band.left_x[sl]      + shift[0]
            left_y  = self.band.left_y[sl]      + shift[1]
            right_x = self.band.right_x[sl]     + shift[0]
            right_y = self.band.right_y[sl]     + shift[1]
            theta   = base_theta[sl] + tile_index*T

            if skip_first:
                spine_x = spine_x[1:]
                spine_y = spine_y[1:]
                left_x  = left_x[1:]
                left_y  = left_y[1:]
                right_x = right_x[1:]
                right_y = right_y[1:]
                theta   = theta[1:]

            return spine_x, spine_y, left_x, left_y, right_x, right_y, theta
        
        if n_start == n_end:
            seg = slice_tile(i_start, i_end, n_start)
            pieces = [seg]
        else:
            pieces = []

            # Head
            pieces.append(slice_tile(i_start, len(base_theta), n_start))

            # Body
            for k in range(n_start + 1, n_end):
                pieces.append(slice_tile(0, len(base_theta), k, skip_first=True))

            # Tail
            pieces.append(slice_tile(0, i_end, n_end, skip_first=True))

        spine_x = np.concatenate([p[0] for p in pieces])
        spine_y = np.concatenate([p[1] for p in pieces])
        left_x  = np.concatenate([p[2] for p in pieces])
        left_y  = np.concatenate([p[3] for p in pieces])
        right_x = np.concatenate([p[4] for p in pieces])
        right_y = np.concatenate([p[5] for p in pieces])
        theta   = np.concatenate([p[6] for p in pieces])

        slt, slx, sly, srt, srx, sry = self._clip_stitches_for_window(theta_start, theta_end)

        return BandWindow(
            theta=theta,
            spine_x=spine_x,
            spine_y=spine_y,
            left_x=left_x,
            left_y=left_y,
            right_x=right_x,
            right_y=right_y,
            stitch_left_theta=slt,
            stitch_left_x=slx,
            stitch_left_y=sly,
            stitch_right_theta=srt,
            stitch_right_x=srx,
            stitch_right_y=sry
        )

    def generate_stitch_guide(self, guide: StitchGuide):
        # 1. Greedy Walk along the RIGHT edge
        dx = np.diff(self.band.right_x)
        dy = np.diff(self.band.right_y)
        ds_segments = np.sqrt(dx**2 + dy**2)
        total_len = np.sum(ds_segments)
        step_size = total_len / guide.count
        
        indices_r = [0]
        accumulated_distance = 0.0
        for i, ds in enumerate(ds_segments):
            accumulated_distance += ds
            if accumulated_distance >= step_size:
                indices_r.append(i + 1)
                accumulated_distance -= step_size
                if len(indices_r) >= guide.count: break

        # 2. Setup 2D Ruling Directions for insetting
        # nx, ny represent the "Left" direction from the spine
        nx_all = -np.sin(self.principal_path.A)
        ny_all = np.cos(self.principal_path.A)

        # 3. Handle Right Stitches (The "Walked" side)
        th_r = self.principal_path.theta[indices_r]
        # s_plus is positive, so subtract inset to move toward spine
        s_r_inset = self.band.s_plus[indices_r] + guide.inset
        
        master_rx = self.principal_path.x[indices_r] + s_r_inset * nx_all[indices_r]
        master_ry = self.principal_path.y[indices_r] + s_r_inset * ny_all[indices_r]

        # 4. Handle Left Stitches (The "Partner" side)
        dm_at_stitches = self.band.delta_minus[indices_r]
        th_l_global = th_r + dm_at_stitches
        
        lx_coords = []
        ly_coords = []
        
        for t in th_l_global:
            n_jumps = int(np.floor(t / self.max_theta))
            residual_t = t % self.max_theta
            idx = np.argmin(np.abs(self.principal_path.theta - residual_t))
            
            # s_minus is negative, so add inset to move toward spine (zero)
            s_l_inset = self.band.s_minus[idx] - guide.inset
            
            # Calculate base position + inset shift + tiling translation
            lx = self.principal_path.x[idx] + (s_l_inset * nx_all[idx]) + (n_jumps * self.delta_vector[0])
            ly = self.principal_path.y[idx] + (s_l_inset * ny_all[idx]) + (n_jumps * self.delta_vector[1])
            
            lx_coords.append(lx)
            ly_coords.append(ly)

        self.master_stitches_L = (th_l_global, np.array(lx_coords), np.array(ly_coords))
        self.master_stitches_R = (th_r, np.array(master_rx), np.array(master_ry))
        self.master_left = (lx_coords[0], ly_coords[0])
        self.master_right = (master_rx[0], master_ry[0])

    def _clip_stitches_for_window(self, theta_start, theta_end):
        T = self.max_theta
        dv = self.delta_vector
        
        def filter_side(master_data):
            m_theta, m_x, m_y = master_data
            win_x, win_y, win_theta = [], [], []

            for theta0, x0, y0 in zip(m_theta, m_x, m_y):

                n_min = int(np.ceil((theta_start - theta0) / T))
                n_max = int(np.floor((theta_end   - theta0) / T))

                for n in range(n_min, n_max + 1):
                    theta_global = theta0 + n * T
                    win_theta.append(theta_global)
                    win_x.append(x0 + n * dv[0])
                    win_y.append(y0 + n * dv[1])

            return np.array(win_theta), np.array(win_x), np.array(win_y)

        lt, lx, ly = filter_side(self.master_stitches_L)
        rt, rx, ry = filter_side(self.master_stitches_R)
        return lt, lx, ly, rt, rx, ry
    
    def plot_3d_manifold(self):
        fig = plt.figure(figsize=(12, 10))
        ax = fig.add_subplot(111, projection='3d')

        # 1. Plot the 3D Spine
        theta_dense = np.linspace(0, 2 * self.q * np.pi, 1000)
        spine_pts = np.array([self.torus_spine_at(t) for t in theta_dense])
        ax.plot(spine_pts[:, 0], spine_pts[:, 1], spine_pts[:, 2], 'r-', label='3D Spine', alpha=0.5)

        # 2. Plot the Ruled Surface (The Band)
        # Create a mesh by sweeping the rulings
        S_minus = self.band.s_minus
        S_plus = self.band.s_plus
        
        # We'll use a subset of points for the mesh to keep it readable
        step = 5 
        for i in range(0, len(self.principal_path.theta), step):
            t = self.principal_path.theta[i]
            P = self.torus_spine_at(t)
            B = self.ruling_direction(t)
            
            # Line from left edge to right edge
            p_left = P + S_minus[i] * B
            p_right = P + S_plus[i] * B
            
            ax.plot([p_left[0], p_right[0]], 
                    [p_left[1], p_right[1]], 
                    [p_left[2], p_right[2]], 'gray', alpha=0.3)


        # 2. Updated Projection Logic (Works for Arc-Length sampled stitches)
        def project_stitch_set(st_th, side_sign):
            pts_3d = []
            for t in st_th:
                # 1. Where is the spine at this theta?
                P = self.torus_spine_at(t)
                # 2. Which way is the ruling pointing at this theta?
                B = self.ruling_direction(t)
                
                # 3. How far out is the edge? (Direct lookup from your Band data)
                # Left side uses s_minus, Right side uses s_plus
                s_edge = np.interp(t % self.max_theta, self.principal_path.theta, 
                                   self.band.s_minus if side_sign > 0 else self.band.s_plus)
                
                # 4. Apply the inset along that same ruling
                # (Moving back toward the spine)
                s_final = s_edge - self.guide.inset if side_sign > 0 else s_edge + self.guide.inset
                
                pts_3d.append(P + s_final * B)
            return np.array(pts_3d)

        # Retrieve x, y from our master sets (index 1 and 2)
        lt = self.master_stitches_L[0]
        rt = self.master_stitches_R[0]

        pts_L = project_stitch_set(lt, -1)
        pts_R = project_stitch_set(rt, 1)

        ax.scatter(pts_L[:, 0], pts_L[:, 1], pts_L[:, 2], color='blue', s=30, label='Left Stitches')
        ax.scatter(pts_R[:, 0], pts_R[:, 1], pts_R[:, 2], color='green', s=30, label='Right Stitches')

        # 3. Force 1:1:1 Scale
        ax.set_box_aspect([1, 1, 1])
        all_pts = np.concatenate([spine_pts, pts_L, pts_R])
        max_range = np.ptp(all_pts, axis=0).max() / 2.0
        mid = np.mean(all_pts, axis=0)
        ax.set_xlim(mid[0] - max_range, mid[0] + max_range)
        ax.set_ylim(mid[1] - max_range, mid[1] + max_range)
        ax.set_zlim(mid[2] - max_range, mid[2] + max_range)

        ax.legend()
        ax.set_axis_off()
        plt.show()

import csv

def export_to_blender_csv(p_net, filename="manifold_data.csv"):
    with open(filename, 'w', newline='') as f:
        writer = csv.writer(f)
        # Header: Type of point, X, Y, Z
        writer.writerow(["type", "x", "y", "z"])
        
        # 1. Export Edges (for the Phantom Mesh)
        for i, t in enumerate(p_net.principal_path.theta):
            P = p_net.torus_spine_at(t)
            B = p_net.ruling_direction(t)
            
            p_l = P + p_net.band.s_minus[i] * B
            p_r = P + p_net.band.s_plus[i] * B
            
            writer.writerow(["edge_l", p_l[0], p_l[1], p_l[2]])
            writer.writerow(["edge_r", p_r[0], p_r[1], p_r[2]])

        # 2. Export Stitches (The "Digital Overlay")
        # Re-using your plot_3d_manifold projection logic
        def get_3d_stitches(st_th, side_sign):
            pts = []
            for t in st_th:
                P = p_net.torus_spine_at(t)
                B = p_net.ruling_direction(t)
                s_edge = np.interp(t % p_net.max_theta, p_net.principal_path.theta, 
                                   p_net.band.s_minus if side_sign > 0 else p_net.band.s_plus)
                s_final = s_edge - p_net.guide.inset if side_sign > 0 else s_edge + p_net.guide.inset
                pts.append(P + s_final * B)
            return pts

        for pt in get_3d_stitches(p_net.master_stitches_L[0], -1):
            writer.writerow(["stitch_l", pt[0], pt[1], pt[2]])
        for pt in get_3d_stitches(p_net.master_stitches_R[0], 1):
            writer.writerow(["stitch_r", pt[0], pt[1], pt[2]])

# Run it

def export_net_to_svg(filename, x, y, x_left, y_left, x_right, y_right, 
                      lx_s, ly_s, rx_s, ry_s, a_knot, scale_factor=1):
    
    # 1. Scale all coordinates
    x, y = x * scale_factor, y * scale_factor
    x_left, y_left = x_left * scale_factor, y_left * scale_factor
    x_right, y_right = x_right * scale_factor, y_right * scale_factor
    lx_s, ly_s = lx_s * scale_factor, ly_s * scale_factor
    rx_s, ry_s = rx_s * scale_factor, ry_s * scale_factor

    # Determine bounding box
    all_x = np.concatenate([x, x_left, x_right, lx_s, rx_s])
    all_y = np.concatenate([y, y_left, y_right, ly_s, ry_s])
    min_x, max_x = np.min(all_x), np.max(all_x)
    min_y, max_y = np.min(all_y), np.max(all_y)
    
    padding = 10
    width = (max_x - min_x) + 2 * padding
    height = (max_y - min_y) + 2 * padding

    # Removed profile='tiny' for better compatibility with modern viewers
    dwg = svgwrite.Drawing(filename, size=(f"{width}mm", f"{height}mm"))
    dwg.viewbox(min_x - padding, min_y - padding, width, height)

    def add_path(px, py, color, width, name, dash=None):
        pts = list(zip(px, py))
        d_str = "M " + " L ".join([f"{p[0]:.4f},{p[1]:.4f}" for p in pts])
        path = dwg.path(d=d_str, fill='none', stroke=color, stroke_width=width, id=name)
        if dash: path.dasharray(dash)
        dwg.add(path)

    # 1. Edges and Spine
    add_path(x, y, 'red', 0.1, 'spine', dash=[1, 1])
    add_path(x_left, y_left, 'black', 0.2, 'left_edge')
    add_path(x_right, y_right, 'black', 0.2, 'right_edge')

    # 2. Draw Standard Stitches
    stitches = dwg.add(dwg.g(id='stitches', stroke='blue', stroke_width=0.1))
    ch_size = 0.05 * scale_factor # Scale the crosshair size with the model
    
    for px, py in zip(np.concatenate([lx_s, rx_s]), np.concatenate([ly_s, ry_s])):
        stitches.add(dwg.line((px - ch_size, py), (px + ch_size, py)))
        stitches.add(dwg.line((px, py - ch_size), (px, py + ch_size)))

    # 3. Draw the "Start Reference" Pair (The Assembly Key)
    # We use your new master_left/right properties
    def draw_ref_marker(pt, color, label):
        px, py = pt[0] * scale_factor, pt[1] * scale_factor
        # Only draw if it's within the current window's bounds
        if min_x <= px <= max_x and min_y <= py <= max_y:
            ref_g = dwg.add(dwg.g(id=label, stroke=color, stroke_width=0.4))
            r_size = ch_size * 2 # Make the reference marker twice as big
            ref_g.add(dwg.line((px - r_size, py), (px + r_size, py)))
            ref_g.add(dwg.line((px, py - r_size), (px, py + r_size)))

    draw_ref_marker(a_knot.master_left, 'magenta', 'key_left')
    draw_ref_marker(a_knot.master_right, 'cyan', 'key_right')

    dwg.save()

def main():
    R = 5
    r = 1
    p = 1
    q = 3

    a_knot = PlanarNet(p, q, R, r)
    a_knot.guide = StitchGuide(inset=0.3, count=80)
    a_knot.generate_stitch_guide(a_knot.guide)
    a_knot.plot_3d_manifold()
    export_to_blender_csv(a_knot)
    print("The total length of the knot's spine is approximately:", a_knot.length)
    average_width = np.mean(a_knot.band.s_plus - a_knot.band.s_minus)
    print("The average width of the band is approximately:", average_width)

    window = a_knot.build_window(5 * np.pi, 7 * np.pi)
    print("Window length (arc-length along spine):", a_knot.get_window_length(5 * np.pi, 7 * np.pi))
    print("Window length (arc-length along spine):", a_knot.get_window_length(7 * np.pi, 11 * np.pi))

    plt.figure(figsize=(10, 8))

    # Spine
    plt.plot(window.spine_x, window.spine_y, 'r--',
             label='Centerline (Spine)', alpha=0.5)

    # Band edges
    plt.plot(window.left_x, window.left_y, 'k-', label='Band Edges')
    plt.plot(window.right_x, window.right_y, 'k-')

    # Fill band
    plt.fill(
        np.concatenate([window.left_x, window.right_x[::-1]]),
        np.concatenate([window.left_y, window.right_y[::-1]]),
        color='gray',
        alpha=0.2
    )

    # Stitch markings (if present)
    if window.stitch_left_x is not None:
        plt.scatter(window.stitch_left_x, window.stitch_left_y,
                    s=5,
                    facecolors='none',
                    edgecolors='green',
                    label='Stitches')

        plt.scatter(window.stitch_right_x, window.stitch_right_y,
                    s=5,
                    facecolors='none',
                    edgecolors='blue')

    if window.stitch_left_x is not None and len(window.stitch_left_x) > 0:
        plt.scatter(a_knot.master_left[0], a_knot.master_left[1],
                    s=10, facecolors='none', edgecolors='magenta',
                    linewidth=2, label='Start Reference (L)')

        plt.scatter(a_knot.master_right[0], a_knot.master_right[1],
                    s=10, facecolors='none', edgecolors='cyan',
                    linewidth=2, label='Start Reference (R)')

    plt.gca().set_aspect('equal')
    plt.title("Planar Net with Stitch Guide")
    plt.legend()
    plt.show()

    export_net_to_svg(
        "planar_net_with_stitches.svg",
        window.spine_x, window.spine_y,
        window.left_x, window.left_y,
        window.right_x, window.right_y,
        window.stitch_left_x, window.stitch_left_y,
        window.stitch_right_x, window.stitch_right_y,
        a_knot,
        scale_factor=10
    )


if __name__ == "__main__":
    main()