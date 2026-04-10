import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
from scipy.ndimage import gaussian_filter
from matplotlib.patches import Ellipse
import matplotlib.patches as mpatches

class TrackerDemo:
    def __init__(self, num_frames=50, num_trackers=100):
        self.num_frames = num_frames
        self.num_trackers = num_trackers
        self.current_frame = 0
        
        # Initialize trackers with square grid motion
        self.trackers = self.generate_trackers()
        self.gaussian_masks = []
        
        self.fig, self.ax = plt.subplots(figsize=(10, 8))
        self.fig.canvas.mpl_connect('button_press_event', self.on_press)
        self.fig.canvas.mpl_connect('button_release_event', self.on_release)
        self.fig.canvas.mpl_connect('motion_notify_event', self.on_motion)
        
        self.drag_start = None
        self.drag_path = []
        
        self.update_display()
        
    def generate_trackers(self):
        # Generate a slightly larger grid of points
        grid_size = int(np.sqrt(self.num_trackers))
        x = np.linspace(0, 240, grid_size)  # Expanded region in the image
        y = np.linspace(0, 240, grid_size)
        xv, yv = np.meshgrid(x, y)
        grid_points = np.stack([xv.ravel(), yv.ravel()], axis=-1)

        # Create trackers that move consistently with the checkerboard
        trackers = np.zeros((self.num_trackers, self.num_frames, 2))
        for i in range(self.num_trackers):
            for f in range(self.num_frames):
                # Add a consistent motion based on the frame number
                offset = np.array([f * 4.0, f * 4.0])  # Match checkerboard motion
                trackers[i, f, :] = grid_points[i % len(grid_points)] + offset

        return trackers
    
    def on_press(self, event):
        if event.inaxes != self.ax or event.xdata is None:
            return
        self.drag_start = (event.xdata, event.ydata)
        self.drag_path = [(event.xdata, event.ydata)]
    
    def on_motion(self, event):
        if self.drag_start is None or event.inaxes != self.ax or event.xdata is None:
            return
        self.drag_path.append((event.xdata, event.ydata))
        self.update_display()
    
    def on_release(self, event):
        if self.drag_start is None or event.inaxes != self.ax or event.xdata is None:
            return

        if event.button == 1:  # Left click
            drag_end = (event.xdata, event.ydata)

            # Calculate the mean (center) and radius (3 standard deviations)
            center_x, center_y = self.drag_start
            radius = np.linalg.norm(np.array(drag_end) - np.array(self.drag_start)) / 3

            # Add the circular Gaussian mask
            self.gaussian_masks.append({
                'center': (center_x, center_y),
                'radius': radius,
                'frame': self.current_frame,
                'target': None,
                'spatial_sdev': radius,
                'temporal_sdev': 5
            })

        elif event.button == 3:  # Right click
            if self.gaussian_masks:
                self.gaussian_masks[-1]['target'] = (event.xdata, event.ydata)
                self.apply_gaussian_mask_effect()

        self.drag_start = None
        self.drag_path = []
        self.update_display()
    
    def apply_gaussian_mask_effect(self):
        mask = self.gaussian_masks[-1]
        if mask['target'] is None:
            return

        center = np.array(mask['center'])
        target = np.array(mask['target'])
        frame = mask['frame']
        spatial_sdev = mask['spatial_sdev']
        temporal_sdev = 2  # Set temporal standard deviation to 2 frames

        # Calculate the adjustment vector (mean to target)
        adjustment_vector = target - center

        self.adjusted_positions_by_frame = {f: [] for f in range(self.num_frames)}  # Store adjusted positions for all frames

        for i in range(self.num_trackers):
            for f in range(self.num_frames):
                pos = self.trackers[i, f]

                # Spatial distance from mask center
                spatial_dist = np.linalg.norm(pos - center)
                spatial_effect = np.exp(-0.5 * (spatial_dist / spatial_sdev) ** 2)

                # Temporal distance from mask frame
                temporal_dist = abs(f - frame)
                temporal_effect = np.exp(-0.5 * (temporal_dist / temporal_sdev) ** 2)

                # Combined effect
                effect = spatial_effect * temporal_effect

                # Apply the adjustment vector scaled by the effect
                adjusted_pos = pos + adjustment_vector * effect

                # Store adjusted positions for each frame
                self.adjusted_positions_by_frame[f].append(adjusted_pos)

        # Convert lists to arrays for easier handling
        self.adjusted_positions_by_frame = {f: np.array(positions) for f, positions in self.adjusted_positions_by_frame.items()}

    def generate_checkerboard(self, size=10, num_squares=8, frame_offset=0):
        # Generate a checkerboard pattern that moves consistently with the grid
        x = np.linspace(0, size * num_squares, size * num_squares) - frame_offset * 1.0
        y = np.linspace(0, size * num_squares, size * num_squares) - frame_offset * 1.0
        xv, yv = np.meshgrid(x, y)
        checkerboard = ((xv // size % 2) == (yv // size % 2)).astype(int)
        return checkerboard

    def update_display(self):
        self.ax.clear()
        self.ax.set_xlim(0, 400)
        self.ax.set_ylim(0, 400)
        self.ax.set_aspect('equal')
        self.ax.set_facecolor('white')

        # Generate and plot the checkerboard background with consistent motion
        checkerboard = self.generate_checkerboard(size=10, num_squares=10, frame_offset=self.current_frame)
        extent = [0, 400, 0, 400]
        self.ax.imshow(checkerboard, cmap='gray', extent=extent, origin='lower', alpha=0.5)

        # Plot current frame trackers (original points)
        positions = self.trackers[:, self.current_frame]
        self.ax.scatter(positions[:, 0], positions[:, 1], c='red', s=50, zorder=3, label='Original')

        # Plot adjusted positions for the current frame if available
        if hasattr(self, 'adjusted_positions_by_frame') and self.current_frame in self.adjusted_positions_by_frame:
            adjusted_positions = self.adjusted_positions_by_frame[self.current_frame]
            self.ax.scatter(adjusted_positions[:, 0], adjusted_positions[:, 1], c='green', s=50, zorder=4, label='Adjusted')

        # Plot Gaussian masks
        for mask in self.gaussian_masks:
            # Plot the main mask circle (1σ)
            circle = plt.Circle(mask['center'], mask['radius'], 
                                fill=True, alpha=0.2, color='blue', zorder=1)
            self.ax.add_patch(circle)

            # Plot the 3σ circle
            three_sigma_circle = plt.Circle(mask['center'], mask['radius'] * 3, 
                                            fill=False, linestyle='--', color='blue', zorder=1)
            self.ax.add_patch(three_sigma_circle)

            if mask['target']:
                self.ax.plot(*mask['target'], 'g*', markersize=15, zorder=2)

        # Plot drag path
        if self.drag_path:
            drag_array = np.array(self.drag_path)
            self.ax.plot(drag_array[:, 0], drag_array[:, 1], 'b-', alpha=0.5, linewidth=2)

        self.ax.set_title(f'Frame {self.current_frame}/{self.num_frames-1}')
        self.ax.legend()
        self.fig.canvas.draw()
    
    def on_key(self, event):
        if event.key == 'left':
            self.current_frame = max(0, self.current_frame - 1)
        elif event.key == 'right':
            self.current_frame = min(self.num_frames - 1, self.current_frame + 1)
        self.update_display()

demo = TrackerDemo()
demo.fig.canvas.mpl_connect('key_press_event', demo.on_key)
plt.show()

# Add a new set of points that appear at frame 20
        if self.current_frame >= 20:
            # Define the new grid of 4 points centered around (50, 50)
            new_points = np.array([
                [48, 48], [48, 52], [52, 48], [52, 52]
            ]) + (self.current_frame - 20) * np.array([4, 4])  # Apply the same movement pattern
            self.ax.scatter(new_points[:, 0], new_points[:, 1], c='blue', s=50, zorder=4, label='New Points')