"""
Disaster-Adaptive Last-Mile Logistics - Geo-Accurate Visualization
==================================================================
Improved version with proper geographic coordinate alignment between
OSMX nodes and hazard shapefiles.

Author: Thesis Project PoC
Dependencies: osmnx, geopandas, shapely, matplotlib, networkx, geopy
"""

from pprint import pprint
import osmnx as ox
import geopandas as gpd
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
from shapely.geometry import Point, LineString, Polygon, box
from geopy.distance import geodesic
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

# Configuration
LOCATION = "La Trinidad, Benguet, Philippines"
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)


class GeoAlignedDisasterLogistics:
    """
    Main class for disaster-adaptive logistics with proper geographic alignment.
    """
    
    def __init__(self, osm_location=LOCATION, hazard_area=None):
        """
        Initialize with separate locations for OSM and hazards.
        
        Parameters:
        -----------
        osm_location : str
            Location string for OSM query (e.g., "La Trinidad, Benguet, Philippines")
        hazard_area : str, optional
            Larger area for hazard data if different from OSM location
        """
        self.osm_location = osm_location
        self.hazard_area = hazard_area or osm_location
        self.G = None
        self.hazard_layers = {}
        self.nodes = None
        self.node_graph = None
        self.crs = 'EPSG:4326'  # WGS84 for geographic coordinates
        self.osm_bounds = None
        
    def load_osm_network(self, network_type='drive'):
        """
        Load OSM road network using OSMNX.
        
        Parameters:
        -----------
        network_type : str
            Type of street network ('drive', 'walk', 'bike', 'all')
        """
        print(f"Loading OSM network for {self.osm_location}...")
        self.G = ox.graph_from_place(self.osm_location, network_type=network_type, which_result=1, retain_all=False, simplify=True)
        self.G = ox.add_edge_bearings(self.G)
        # Ensure CRS is WGS84 for geographic coordinates
        self.G = ox.project_graph(self.G, to_crs=self.crs)
        
        print(f"Loaded {len(self.G.nodes)} nodes and {len(self.G.edges)} edges")
        
        # Get bounding box for reference
        nodes_gdf = ox.graph_to_gdfs(self.G, edges=False)
        self.osm_bounds = nodes_gdf.total_bounds
        print(f"OSM network bounds: {self.osm_bounds}")
        
        return self.G
    
    def load_noah_flood_data(self, shapefile_path, clip_to_osm=True):
        """
        Load Project NOAH flood hazard shapefile.
        
        Parameters:
        -----------
        shapefile_path : str
            Path to the flood shapefile
        clip_to_osm : bool
            If True, clip hazard data to OSM network bounds
        """
        print(f"Loading NOAH flood hazard data from {shapefile_path}...")
        flood_gdf = gpd.read_file(shapefile_path)
        
        # Ensure CRS matches OSM data (WGS84)
        if flood_gdf.crs != self.crs:
            flood_gdf = flood_gdf.to_crs(self.crs)
        
        # Clip to OSM bounds if requested
        if clip_to_osm and self.G is not None and self.osm_bounds is not None:
            osm_bbox = box(*self.osm_bounds)
            original_count = len(flood_gdf)
            # Use intersection instead of contains for better clipping
            flood_gdf = flood_gdf[flood_gdf.intersects(osm_bbox)].copy()
            print(f"Clipped flood data from {original_count} to {len(flood_gdf)} features")
        
        # Standardize flood column
        possible_columns = ['Var', 'VAR', 'DEPTH', 'Depth', 'depth', 
                          'RATING', 'Rating', 'rating', 'CLASS', 'Class',
                          'HEIGHT', 'Height', 'LEVEL', 'Level']
        
        flood_col = None
        for col in possible_columns:
            if col in flood_gdf.columns:
                flood_col = col
                break
        
        if flood_col:
            print(f"Found flood classification column: '{flood_col}'")
            # Standardize to 'FLOOD_LEVEL'
            flood_gdf['FLOOD_LEVEL'] = flood_gdf[flood_col]
            
            # DEBUG: Print unique values before conversion
            unique_vals = flood_gdf['FLOOD_LEVEL'].unique()
            print(f"Unique values in flood column (before conversion): {unique_vals}")
            
            # Try to convert to numeric if possible
            try:
                # Convert to numeric
                flood_gdf['FLOOD_LEVEL_NUM'] = pd.to_numeric(flood_gdf['FLOOD_LEVEL'], errors='coerce')
                
                # Check what numeric values we have
                numeric_vals = sorted(flood_gdf['FLOOD_LEVEL_NUM'].dropna().unique())
                print(f"Flood levels (numeric): {numeric_vals}")
                
                # Based on your output: values are 1, 2, 3 (codes, not actual depths)
                # Map numeric codes to actual depth categories according to NOAH standards:
                # 1 = Low (0-0.5m)
                # 2 = Medium (0.5-1.5m)  
                # 3 = High (>1.5m)
                
                print("\nMapping numeric codes to flood depth categories:")
                print("  1 → Low (0-0.5m)")
                print("  2 → Medium (0.5-1.5m)")
                print("  3 → High (>1.5m)")
                
                # Create mapping dictionary
                code_to_category = {
                    1.0: 'Low (0-0.5m)',
                    2.0: 'Medium (0.5-1.5m)',
                    3.0: 'High (>1.5m)',
                    # Add any other possible codes
                    1: 'Low (0-0.5m)',
                    2: 'Medium (0.5-1.5m)',
                    3: 'High (>1.5m)',
                }
                
                # Map numeric codes to categories
                flood_gdf['FLOOD_CATEGORY'] = flood_gdf['FLOOD_LEVEL_NUM'].map(code_to_category)
                
                # For any unmapped values, try to categorize based on actual depth if it's a float
                unmapped_mask = flood_gdf['FLOOD_CATEGORY'].isna() & flood_gdf['FLOOD_LEVEL_NUM'].notna()
                if unmapped_mask.any():
                    print(f"Warning: {unmapped_mask.sum()} values not mapped by code, using depth-based categorization")
                    
                    def categorize_by_depth(depth):
                        if pd.isna(depth):
                            return 'Unknown'
                        elif depth < 0.5:
                            return 'Low (0-0.5m)'
                        elif depth < 1.5:
                            return 'Medium (0.5-1.5m)'
                        else:
                            return 'High (>1.5m)'
                    
                    flood_gdf.loc[unmapped_mask, 'FLOOD_CATEGORY'] = flood_gdf.loc[unmapped_mask, 'FLOOD_LEVEL_NUM'].apply(categorize_by_depth)
                
                # Fill any remaining NaN with 'Unknown'
                flood_gdf['FLOOD_CATEGORY'] = flood_gdf['FLOOD_CATEGORY'].fillna('Unknown')
                
                # DEBUG: Show distribution
                category_counts = flood_gdf['FLOOD_CATEGORY'].value_counts()
                print(f"Flood category distribution: {dict(category_counts)}")
                
                # Also store the numeric codes for reference
                print(f"Numeric code distribution:")
                code_counts = flood_gdf['FLOOD_LEVEL_NUM'].value_counts().sort_index()
                for code, count in code_counts.items():
                    category = code_to_category.get(float(code), 'Unknown')
                    print(f"  Code {code}: {count} features → {category}")
                    
            except Exception as e:
                print(f"Error converting flood levels: {e}")
                print(f"Flood levels (raw): {sorted(flood_gdf['FLOOD_LEVEL'].dropna().unique())}")
        else:
            print("WARNING: No flood classification column found")
            print(f"Available columns: {flood_gdf.columns.tolist()}")
        
        print(f"Loaded {len(flood_gdf)} flood hazard features")
        return flood_gdf
    
    def load_noah_landslide_data(self, shapefile_path, clip_to_osm=True):
        """
        Load Project NOAH landslide hazard shapefile.
        
        Parameters:
        -----------
        shapefile_path : str
            Path to the landslide shapefile
        clip_to_osm : bool
            If True, clip hazard data to OSM network bounds
        """
        print(f"Loading NOAH landslide hazard data from {shapefile_path}...")
        landslide_gdf = gpd.read_file(shapefile_path)
        
        # Ensure CRS matches OSM data (WGS84)
        if landslide_gdf.crs != self.crs:
            landslide_gdf = landslide_gdf.to_crs(self.crs)
        
        # Clip to OSM bounds if requested
        if clip_to_osm and self.G is not None and self.osm_bounds is not None:
            osm_bbox = box(*self.osm_bounds)
            original_count = len(landslide_gdf)
            landslide_gdf = landslide_gdf[landslide_gdf.intersects(osm_bbox)].copy()
            print(f"Clipped landslide data from {original_count} to {len(landslide_gdf)} features")
        
        # Standardize susceptibility column
        possible_columns = ['SUSCEPT', 'Suscept', 'suscept', 'RATING', 'Rating', 
                          'rating', 'HAZARD', 'Hazard', 'hazard', 'CLASS', 'Class',
                          'LEVEL', 'Level', 'level', 'TYPE', 'Type', 'type', 'LH', 'lh']
        
        suscept_col = None
        for col in possible_columns:
            if col in landslide_gdf.columns:
                suscept_col = col
                break
        
        if suscept_col:
            print(f"Found susceptibility column: '{suscept_col}'")
            
            # Map numeric codes to text labels
            if suscept_col in ['LH', 'lh']:
                mapping = {1: 'Low', 2: 'Moderate', 3: 'High', 4: 'Very High'}
                landslide_gdf['SUSCEPT'] = landslide_gdf[suscept_col].map(mapping)
            else:
                landslide_gdf['SUSCEPT'] = landslide_gdf[suscept_col]
            
            # Standardize to title case
            landslide_gdf['SUSCEPT'] = landslide_gdf['SUSCEPT'].astype(str).str.title()
            
            # Clean up values
            suscept_mapping = {
                'Low': 'Low',
                'Moderate': 'Moderate',
                'High': 'High',
                'Very High': 'Very High',
                'Very_High': 'Very High',
                'Moderately High': 'Moderate',  # Some shapefiles use this
                'Veryhigh': 'Very High'
            }
            
            landslide_gdf['SUSCEPT'] = landslide_gdf['SUSCEPT'].map(
                lambda x: suscept_mapping.get(x, x)
            )
            
            print(f"Landslide susceptibility levels: {sorted(landslide_gdf['SUSCEPT'].dropna().unique())}")
        
        print(f"Loaded {len(landslide_gdf)} landslide hazard features")
        return landslide_gdf
    
    def load_hazards_with_alignment(self, flood_path=None, landslide_path=None, clip_to_osm=True):
        """
        Load hazard data and ensure proper alignment with OSM network.
        
        Parameters:
        -----------
        flood_path : str, optional
            Path to flood shapefile
        landslide_path : str, optional
            Path to landslide shapefile
        clip_to_osm : bool
            If True, clip hazards to OSM network area
        """
        print("Loading and aligning hazard data with OSM network...")
        
        # Load hazards
        if flood_path:
            self.hazard_layers['flood'] = self.load_noah_flood_data(flood_path, clip_to_osm)
        
        if landslide_path:
            self.hazard_layers['landslide'] = self.load_noah_landslide_data(landslide_path, clip_to_osm)
        
        # Check alignment
        if self.G is not None and self.hazard_layers:
            print("\nChecking geographic alignment...")
            
            # Get combined bounds of hazards
            all_hazard_features = []
            for layer_name, gdf in self.hazard_layers.items():
                if len(gdf) > 0:
                    all_hazard_features.append(gdf)
            
            if all_hazard_features:
                combined_hazards = gpd.GeoDataFrame(pd.concat(all_hazard_features, ignore_index=True))
                hazard_bounds = combined_hazards.total_bounds
                
                print(f"OSM bounds:    Min Lon={self.osm_bounds[0]:.5f}, Min Lat={self.osm_bounds[1]:.5f}")
                print(f"                Max Lon={self.osm_bounds[2]:.5f}, Max Lat={self.osm_bounds[3]:.5f}")
                print(f"Hazard bounds: Min Lon={hazard_bounds[0]:.5f}, Min Lat={hazard_bounds[1]:.5f}")
                print(f"                Max Lon={hazard_bounds[2]:.5f}, Max Lat={hazard_bounds[3]:.5f}")
                
                # Calculate overlap percentage
                overlap_width = min(self.osm_bounds[2], hazard_bounds[2]) - max(self.osm_bounds[0], hazard_bounds[0])
                overlap_height = min(self.osm_bounds[3], hazard_bounds[3]) - max(self.osm_bounds[1], hazard_bounds[1])
                
                if overlap_width > 0 and overlap_height > 0:
                    overlap_area = overlap_width * overlap_height
                    osm_area = (self.osm_bounds[2] - self.osm_bounds[0]) * (self.osm_bounds[3] - self.osm_bounds[1])
                    overlap_percentage = (overlap_area / osm_area) * 100
                    print(f"Overlap area: {overlap_percentage:.1f}% of OSM area")
                else:
                    print("WARNING: No overlap between OSM network and hazard data!")
        
        return self.hazard_layers
    
    def generate_nodes_in_osm_network(self, n_nodes, avoid_hazards=True, hazard_buffer=50):
        """
        Generate nodes directly on OSM network with optional hazard avoidance.
        
        Parameters:
        -----------
        n_nodes : int
            Number of nodes to generate
        avoid_hazards : bool
            If True, try to avoid high hazard zones
        hazard_buffer : float
            Buffer distance in meters to avoid hazards
            
        Returns:
        --------
        list of tuples : [(node_id, lat, lon), ...]
        """
        print(f"Generating {n_nodes} nodes in OSM network...")
        
        # Get all nodes from the graph
        nodes_gdf = ox.graph_to_gdfs(self.G, edges=False)
        all_nodes = list(self.G.nodes(data=True))
        
        # Create hazard mask if avoiding hazards
        if avoid_hazards and self.hazard_layers:
            # Identify high-risk areas
            high_risk_areas = []
            
            for layer_name, gdf in self.hazard_layers.items():
                if layer_name == 'landslide' and 'SUSCEPT' in gdf.columns:
                    # Get high/very high landslide areas
                    high_landslide = gdf[gdf['SUSCEPT'].isin(['High', 'Very High'])]
                    if len(high_landslide) > 0:
                        print(f"Found {len(high_landslide)} high/very high landslide zones")
                        # Convert buffer from meters to approximate degrees (1 degree ≈ 111km at equator)
                        buffer_degrees = hazard_buffer / 111000
                        high_landslide_buffered = high_landslide.copy()
                        high_landslide_buffered['geometry'] = high_landslide_buffered.geometry.buffer(buffer_degrees)
                        high_risk_areas.append(high_landslide_buffered)
                
                elif layer_name == 'flood' and 'FLOOD_CATEGORY' in gdf.columns:
                    # Get high flood areas (category 3 = High (>1.5m))
                    high_flood = gdf[gdf['FLOOD_CATEGORY'] == 'High (>1.5m)']
                    if len(high_flood) > 0:
                        print(f"Found {len(high_flood)} high flood zones (>1.5m)")
                        buffer_degrees = hazard_buffer / 111000
                        high_flood_buffered = high_flood.copy()
                        high_flood_buffered['geometry'] = high_flood_buffered.geometry.buffer(buffer_degrees)
                        high_risk_areas.append(high_flood_buffered)
            
            # Combine all high-risk areas
            if high_risk_areas:
                high_risk_combined = gpd.GeoDataFrame(pd.concat(high_risk_areas, ignore_index=True))
                high_risk_union = high_risk_combined.unary_union
                
                # Filter nodes outside high-risk areas
                safe_nodes = []
                for node_id, data in all_nodes:
                    point = Point(data['x'], data['y'])
                    if not high_risk_union.contains(point):
                        safe_nodes.append((node_id, data['y'], data['x']))
                
                print(f"Found {len(safe_nodes)} safe nodes (outside high-risk zones)")
                
                if len(safe_nodes) >= n_nodes:
                    # Sample from safe nodes
                    sampled_nodes = np.random.choice(len(safe_nodes), size=n_nodes, replace=False)
                    self.nodes = [safe_nodes[i] for i in sampled_nodes]
                    print(f"Selected {n_nodes} nodes from safe locations")
                else:
                    print(f"Warning: Only {len(safe_nodes)} safe nodes found. Using mixed sampling.")
                    # Mix safe and regular nodes
                    self.nodes = safe_nodes
                    remaining = n_nodes - len(safe_nodes)
                    if remaining > 0:
                        additional = np.random.choice(len(all_nodes), size=remaining, replace=False)
                        for idx in additional:
                            node_id, data = all_nodes[idx]
                            self.nodes.append((node_id, data['y'], data['x']))
                        print(f"Added {remaining} additional nodes (may be in hazard zones)")
            else:
                # No high-risk areas identified, use random sampling
                print("No high-risk areas identified, using random sampling")
                sampled_nodes = np.random.choice(len(all_nodes), size=n_nodes, replace=False)
                self.nodes = []
                for i in sampled_nodes:
                    data = all_nodes[i][1]
                    point = Point(data['x'], data['y'])
                    self.nodes.append((i, data['y'], data['x']))
        else:
            # Simple random sampling
            print("Using simple random sampling (no hazard avoidance)")
            sampled_nodes = np.random.choice(len(all_nodes), size=n_nodes, replace=False)
            self.nodes = []
            for i in sampled_nodes:
                    data = all_nodes[i][1]
                    point = Point(data['x'], data['y'])
                    self.nodes.append((i, data['y'], data['x']))
        
        print(f"Generated {len(self.nodes)} nodes")
        return self.nodes
    
    def _add_scale_bar(self, ax, bounds, position='lower left'):
        """
        Add a scale bar to the plot using geographic coordinates.
        
        Parameters:
        -----------
        ax : matplotlib axis
            Axis to add scale bar to
        bounds : tuple
            (min_lon, min_lat, max_lon, max_lat)
        position : str
            Position for scale bar
        """
        # Calculate approximate scale (1 degree ≈ 111km)
        width_degrees = bounds[2] - bounds[0]
        
        # Choose appropriate scale (1km, 5km, or 10km)
        target_distances = [1000, 5000, 10000]  # meters
        target_distance = None
        
        for dist in target_distances:
            dist_degrees = dist / 111000  # Convert meters to degrees
            if dist_degrees < width_degrees * 0.3:  # Scale bar should be less than 30% of plot width
                target_distance = dist
                dist_degrees_needed = dist_degrees
                break
        
        if target_distance is None:
            target_distance = 1000
            dist_degrees_needed = 1000 / 111000
        
        # Determine position
        if position == 'lower left':
            x_pos = bounds[0] + width_degrees * 0.05
            y_pos = bounds[1] + (bounds[3] - bounds[1]) * 0.05
        elif position == 'lower right':
            x_pos = bounds[2] - width_degrees * 0.05 - dist_degrees_needed
            y_pos = bounds[1] + (bounds[3] - bounds[1]) * 0.05
        else:
            x_pos = bounds[0] + width_degrees * 0.05
            y_pos = bounds[1] + (bounds[3] - bounds[1]) * 0.05
        
        # Draw scale bar
        ax.plot([x_pos, x_pos + dist_degrees_needed], [y_pos, y_pos], 
                color='black', linewidth=3)
        ax.plot([x_pos, x_pos], [y_pos - 0.0001, y_pos + 0.0001], 
                color='black', linewidth=2)
        ax.plot([x_pos + dist_degrees_needed, x_pos + dist_degrees_needed], 
                [y_pos - 0.0001, y_pos + 0.0001], 
                color='black', linewidth=2)
        
        # Add label
        if target_distance >= 1000:
            label = f'{target_distance/1000:.0f} km'
        else:
            label = f'{target_distance:.0f} m'
        
        ax.text(x_pos + dist_degrees_needed/2, y_pos + 0.0002, label,
                ha='center', va='bottom', fontsize=9, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8))
    
    def visualize_road_network_only(self, figsize=(15, 12), filename='01_road_network.png'):
        """
        Create visualization of just the OSM road network.
        
        Parameters:
        -----------
        figsize : tuple
            Figure size
        filename : str
            Filename to save the plot
        """
        print(f"Creating road network visualization...")
        
        fig, ax = plt.subplots(figsize=figsize)
        
        # Plot OSM network
        ox.plot_graph(
            self.G, 
            ax=ax, 
            node_size=0, 
            edge_color='gray', 
            edge_linewidth=0.5,
            show=False,
            close=False
        )
        
        ax.set_title(f'OSM Road Network\n{self.osm_location}', 
                     fontsize=14, fontweight='bold')
        ax.set_xlabel('Longitude (EPSG:4326)')
        ax.set_ylabel('Latitude (EPSG:4326)')
        
        # Add grid for better spatial reference
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        
        # Add scale bar
        if self.osm_bounds is not None:
            self._add_scale_bar(ax, self.osm_bounds, position='lower right')
        
        plt.tight_layout()
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"Saved road network visualization to {filename}")
        
        return fig, ax
    
    def visualize_nodes_on_network(self, figsize=(15, 12), filename='02_nodes_on_network.png'):
        """
        Create visualization of nodes on the OSM road network.
        
        Parameters:
        -----------
        figsize : tuple
            Figure size
        filename : str
            Filename to save the plot
        """
        print(f"Creating nodes on network visualization...")
        
        fig, ax = plt.subplots(figsize=figsize)
        
        # Plot OSM network
        ox.plot_graph(
            self.G, 
            ax=ax, 
            node_size=0, 
            edge_color='gray', 
            edge_linewidth=0.5,
            show=False,
            close=False
        )
        
        # Plot generated nodes if available
        if self.nodes:
            lats = [node[1] for node in self.nodes]
            lons = [node[2] for node in self.nodes]
            
            ax.scatter(lons, lats, c='red', s=150, zorder=5, 
                      alpha=0.9, edgecolors='black', linewidth=2,
                      label=f'Delivery Points (n={len(self.nodes)})')
            
            # Annotate nodes
            for i, (node_id, lat, lon) in enumerate(self.nodes):
                ax.annotate(str(i), (lon, lat), fontsize=8, fontweight='bold',
                           ha='center', va='center', color='white', zorder=6,
                           bbox=dict(boxstyle='circle,pad=0.1', facecolor='red', alpha=0.7))
        
        ax.set_title(f'Generated Nodes on OSM Network\n{self.osm_location}', 
                     fontsize=14, fontweight='bold')
        ax.set_xlabel('Longitude (EPSG:4326)')
        ax.set_ylabel('Latitude (EPSG:4326)')
        
        # Add grid for better spatial reference
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        
        # Add scale bar
        if self.osm_bounds is not None:
            self._add_scale_bar(ax, self.osm_bounds, position='lower right')
        
        # Add legend
        if self.nodes:
            ax.legend(loc='upper right', fontsize=9)
        
        plt.tight_layout()
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"Saved nodes on network visualization to {filename}")
        
        return fig, ax
    
    def visualize_hazards_on_network(self, figsize=(15, 12), filename='03_hazards_on_network.png'):
        """
        Create visualization of hazards on the OSM road network.
        
        Parameters:
        -----------
        figsize : tuple
            Figure size
        filename : str
            Filename to save the plot
        """
        print(f"Creating hazards on network visualization...")
        
        fig, ax = plt.subplots(figsize=figsize)
        
        # Plot OSM network
        ox.plot_graph(
            self.G, 
            ax=ax, 
            node_size=0, 
            edge_color='gray', 
            edge_linewidth=0.5,
            show=False,
            close=False
        )
        
        legend_elements = [Patch(facecolor='gray', label='Road Network')]
        
        # Color mappings
        suscept_color_map = {
            'Low': "#FFC800",      # Yellow
            'Moderate': "#FF9900", # Orange
            'High': '#FF0000',     # Red
            'Very High': '#8B0000' # Dark Red
        }
        
        flood_color_map = {
            'Low (0-0.5m)': "#24A0EE",    # Very light blue
            'Medium (0.5-1.5m)': "#1178DF", # Medium blue
            'High (>1.5m)': "#005CB8",    # Dark blue
            'Unknown': '#24A0EE'          # Light blue for unknown
        }
        
        # Plot hazard layers
        for layer_name, gdf in self.hazard_layers.items():
            if len(gdf) == 0:
                continue
                
            if layer_name == 'flood':
                print(f"\nDEBUG: Processing flood layer with {len(gdf)} features")
                print(f"Columns in flood data: {gdf.columns.tolist()}")
                
                if 'FLOOD_CATEGORY' in gdf.columns:
                    print(f"Using FLOOD_CATEGORY for visualization")
                    # Get unique categories present in the data
                    unique_categories = gdf['FLOOD_CATEGORY'].dropna().unique()
                    print(f"Unique flood categories: {unique_categories}")
                    
                    # Plot each category
                    categories_in_order = ['Low (0-0.5m)', 'Medium (0.5-1.5m)', 'High (>1.5m)', 'Unknown']
                    
                    for category in categories_in_order:
                        if category in unique_categories:
                            subset = gdf[gdf['FLOOD_CATEGORY'] == category]
                            print(f"  Category '{category}': {len(subset)} features")
                            
                            if len(subset) > 0:
                                color = flood_color_map.get(category, '#1197EB')
                                # Plot without edgecolor to avoid outlines
                                subset.plot(ax=ax, color=color, alpha=0.7, edgecolor=None, linewidth=0)
                                legend_elements.append(
                                    Patch(facecolor=color, alpha=0.7, 
                                         label=f'Flood: {category}')
                                )
                else:
                    print("No FLOOD_CATEGORY column found, using fallback method")
                    if 'FLOOD_LEVEL' in gdf.columns:
                        # Try to map numeric codes directly
                        print(f"Mapping FLOOD_LEVEL values: {gdf['FLOOD_LEVEL'].unique()}")
                        
                        # Create a copy for plotting
                        gdf_plot = gdf.copy()
                        
                        # Map numeric codes to categories
                        code_mapping = {
                            1: 'Low (0-0.5m)',
                            2: 'Medium (0.5-1.5m)',
                            3: 'High (>1.5m)',
                            1.0: 'Low (0-0.5m)',
                            2.0: 'Medium (0.5-1.5m)',
                            3.0: 'High (>1.5m)',
                        }
                        
                        gdf_plot['FLOOD_CAT_PLOT'] = gdf_plot['FLOOD_LEVEL'].map(code_mapping)
                        gdf_plot['FLOOD_CAT_PLOT'] = gdf_plot['FLOOD_CAT_PLOT'].fillna('Unknown')
                        
                        for category in ['Low (0-0.5m)', 'Medium (0.5-1.5m)', 'High (>1.5m)', 'Unknown']:
                            subset = gdf_plot[gdf_plot['FLOOD_CAT_PLOT'] == category]
                            if len(subset) > 0:
                                color = flood_color_map.get(category, '#66CCFF')
                                subset.plot(ax=ax, color=color, alpha=0.7, edgecolor=None, linewidth=0)
                                legend_elements.append(
                                    Patch(facecolor=color, alpha=0.7, 
                                         label=f'Flood: {category}')
                                )
                    else:
                        # Last resort: plot all as unknown
                        print("No classification columns found, plotting all as flood hazard")
                        gdf.plot(ax=ax, color='blue', alpha=0.3, edgecolor='darkblue', linewidth=0.5)
                        legend_elements.append(
                            Patch(facecolor='blue', alpha=0.3, edgecolor='darkblue', label='Flood Hazard')
                        )
            
            elif layer_name == 'landslide':
                print(f"\nDEBUG: Processing landslide layer with {len(gdf)} features")
                
                if 'SUSCEPT' in gdf.columns:
                    # Standardize susceptibility labels
                    gdf['SUSCEPT_DISPLAY'] = gdf['SUSCEPT'].astype(str).str.title()
                    
                    for suscept_level in ['Low', 'Moderate', 'High', 'Very High']:
                        subset = gdf[gdf['SUSCEPT_DISPLAY'] == suscept_level]
                        if len(subset) > 0:
                            color = suscept_color_map.get(suscept_level, '#FFA500')
                            subset.plot(ax=ax, color=color, alpha=0.4, edgecolor='black', linewidth=0.5)
                            legend_elements.append(
                                Patch(facecolor=color, alpha=0.4, label=f'Landslide: {suscept_level}')
                            )
                else:
                    print("No susceptibility column found, using default color")
                    gdf.plot(ax=ax, color='orange', alpha=0.4, edgecolor='black', linewidth=0.5)
                    legend_elements.append(
                        Patch(facecolor='orange', alpha=0.4, label='Landslide Hazard')
                    )
        
        ax.set_title(f'Hazard Data on OSM Network\n{self.osm_location}', 
                     fontsize=14, fontweight='bold')
        ax.set_xlabel('Longitude (EPSG:4326)')
        ax.set_ylabel('Latitude (EPSG:4326)')
        
        # Add grid for better spatial reference
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        
        # Add scale bar
        if self.osm_bounds is not None:
            self._add_scale_bar(ax, self.osm_bounds, position='lower right')
        
        ax.legend(handles=legend_elements, loc='upper right', fontsize=9)
        plt.tight_layout()
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"Saved hazards on network visualization to {filename}")
        
        return fig, ax
    
    def visualize_geographically_aligned_map(self, figsize=(15, 12), show_bbox=False, show_scale=True, filename='04_complete_map.png'):
        """
        Create a properly aligned visualization with OSM network, hazards, and nodes.
        
        Parameters:
        -----------
        figsize : tuple
            Figure size
        show_bbox : bool
            If True, show bounding boxes for reference
        show_scale : bool
            If True, add a scale bar to the plot
        filename : str
            Filename to save the plot
        """
        print("Creating complete geographically aligned visualization...")
        
        fig, ax = plt.subplots(figsize=figsize)
        
        # Plot OSM network
        ox.plot_graph(
            self.G, 
            ax=ax, 
            node_size=0, 
            edge_color='gray', 
            edge_linewidth=0.5,
            show=False,
            close=False
        )
        
        legend_elements = [Patch(facecolor='gray', label='Road Network')]
        
        # Color mappings
        suscept_color_map = {
            'Low': "#FFC800",      # Yellow
            'Moderate': "#FF9900", # Orange
            'High': '#FF0000',     # Red
            'Very High': '#8B0000' # Dark Red
        }
        
        flood_color_map = {
            'Low (0-0.5m)': "#24A0EE",    # Very light blue
            'Medium (0.5-1.5m)': "#1178DF", # Medium blue
            'High (>1.5m)': "#005CB8",    # Dark blue
            'Unknown': '#24A0EE'       # Light blue for unknown
        }
        
        # Plot hazard layers
        for layer_name, gdf in self.hazard_layers.items():
            if len(gdf) == 0:
                continue
                
            if layer_name == 'flood':
                if 'FLOOD_CATEGORY' in gdf.columns:
                    # Plot by category
                    categories_in_order = ['Low (0-0.5m)', 'Medium (0.5-1.5m)', 'High (>1.5m)', 'Unknown']
                    
                    for category in categories_in_order:
                        if category in gdf['FLOOD_CATEGORY'].values:
                            subset = gdf[gdf['FLOOD_CATEGORY'] == category]
                            if len(subset) > 0:
                                color = flood_color_map.get(category, '#66CCFF')
                                subset.plot(ax=ax, color=color, alpha=0.7, edgecolor=None, linewidth=0)
                                legend_elements.append(
                                    Patch(facecolor=color, alpha=0.7, 
                                         label=f'Flood: {category}')
                                )
                elif 'FLOOD_LEVEL' in gdf.columns:
                    # Fallback: map numeric codes
                    gdf_plot = gdf.copy()
                    code_mapping = {
                        1: 'Low (0-0.5m)',
                        2: 'Medium (0.5-1.5m)',
                        3: 'High (>1.5m)',
                        1.0: 'Low (0-0.5m)',
                        2.0: 'Medium (0.5-1.5m)',
                        3.0: 'High (>1.5m)',
                    }
                    gdf_plot['FLOOD_CAT_PLOT'] = gdf_plot['FLOOD_LEVEL'].map(code_mapping)
                    gdf_plot['FLOOD_CAT_PLOT'] = gdf_plot['FLOOD_CAT_PLOT'].fillna('Unknown')
                    
                    for category in ['Low (0-0.5m)', 'Medium (0.5-1.5m)', 'High (>1.5m)', 'Unknown']:
                        subset = gdf_plot[gdf_plot['FLOOD_CAT_PLOT'] == category]
                        if len(subset) > 0:
                            color = flood_color_map.get(category, '#66CCFF')
                            subset.plot(ax=ax, color=color, alpha=0.7, edgecolor=None, linewidth=0)
                            legend_elements.append(
                                Patch(facecolor=color, alpha=0.7, 
                                     label=f'Flood: {category}')
                            )
                else:
                    gdf.plot(ax=ax, color='blue', alpha=0.3, edgecolor='darkblue', linewidth=0.5)
                    legend_elements.append(
                        Patch(facecolor='blue', alpha=0.3, edgecolor='darkblue', label='Flood Hazard')
                    )
            
            elif layer_name == 'landslide':
                if 'SUSCEPT' in gdf.columns:
                    # Standardize susceptibility labels
                    gdf['SUSCEPT_DISPLAY'] = gdf['SUSCEPT'].astype(str).str.title()
                    
                    for suscept_level in ['Low', 'Moderate', 'High', 'Very High']:
                        subset = gdf[gdf['SUSCEPT_DISPLAY'] == suscept_level]
                        if len(subset) > 0:
                            color = suscept_color_map.get(suscept_level, '#FFA500')
                            subset.plot(ax=ax, color=color, alpha=0.4, edgecolor='black', linewidth=0.5)
                            legend_elements.append(
                                Patch(facecolor=color, alpha=0.4, label=f'Landslide: {suscept_level}')
                            )
                else:
                    gdf.plot(ax=ax, color='orange', alpha=0.4, edgecolor='black', linewidth=0.5)
                    legend_elements.append(
                        Patch(facecolor='orange', alpha=0.4, label='Landslide Hazard')
                    )
        
        # Plot generated nodes if available
        if self.nodes:
            lats = [node[1] for node in self.nodes]
            lons = [node[2] for node in self.nodes]
            
            ax.scatter(lons, lats, c='red', s=150, zorder=5, 
                      alpha=0.9, edgecolors='black', linewidth=2,
                      label=f'Delivery Points (n={len(self.nodes)})')
            
            # Annotate nodes
            for i, (node_id, lat, lon) in enumerate(self.nodes):
                ax.annotate(str(i), (lon, lat), fontsize=8, fontweight='bold',
                           ha='center', va='center', color='white', zorder=6,
                           bbox=dict(boxstyle='circle,pad=0.1', facecolor='red', alpha=0.7))
        
        # Show bounding boxes for debugging
        if show_bbox and self.osm_bounds is not None:
            rect = Rectangle((self.osm_bounds[0], self.osm_bounds[1]),
                            self.osm_bounds[2] - self.osm_bounds[0],
                            self.osm_bounds[3] - self.osm_bounds[1],
                            fill=False, edgecolor='blue', linewidth=2, linestyle='--',
                            zorder=10)
            ax.add_patch(rect)
            legend_elements.append(
                Patch(facecolor='none', edgecolor='blue', linestyle='--', label='OSM Bounds')
            )
        
        # Add scale bar
        if show_scale and self.osm_bounds is not None:
            self._add_scale_bar(ax, self.osm_bounds, position='lower right')
        
        ax.set_title(f'Complete Map: OSM Network, Hazards, and Nodes\n{self.osm_location}', 
                     fontsize=14, fontweight='bold')
        ax.set_xlabel('Longitude (EPSG:4326)')
        ax.set_ylabel('Latitude (EPSG:4326)')
        
        # Add grid for better spatial reference
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        
        ax.legend(handles=legend_elements, loc='upper right', fontsize=9)
        plt.tight_layout()
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"Saved complete visualization to {filename}")
        
        return fig, ax
    
    def calculate_node_hazard_exposure(self):
        """
        Calculate hazard exposure for each generated node.
        
        Returns:
        --------
        DataFrame with node hazard exposure analysis
        """
        if not self.nodes:
            raise ValueError("No nodes generated. Call generate_nodes_in_osm_network() first.")
        
        exposure_data = []

        for i, (node_id, lat, lon) in enumerate(self.nodes):
            point = Point(lon, lat)
            exposure = {'node_id': i, 'osm_id': node_id, 'lat': lat, 'lon': lon}
            
            # Check exposure to each hazard layer
            for layer_name, gdf in self.hazard_layers.items():
                if len(gdf) == 0:
                    continue
                    
                if layer_name == 'flood':
                    # Check flood exposure
                    flood_zones = gdf[gdf.contains(point)]
                    in_flood = len(flood_zones) > 0
                    exposure['in_flood_zone'] = in_flood
                    
                    if in_flood:
                        # Get the flood zone information
                        flood_zone = flood_zones.iloc[0]
                        
                        # Try to get category from FLOOD_CATEGORY column
                        if 'FLOOD_CATEGORY' in flood_zone:
                            exposure['flood_category'] = flood_zone['FLOOD_CATEGORY']
                        elif 'FLOOD_LEVEL' in flood_zone:
                            # Map numeric code to category
                            code = flood_zone['FLOOD_LEVEL']
                            code_mapping = {
                                1: 'Low (0-0.5m)',
                                2: 'Medium (0.5-1.5m)',
                                3: 'High (>1.5m)',
                                1.0: 'Low (0-0.5m)',
                                2.0: 'Medium (0.5-1.5m)',
                                3.0: 'High (>1.5m)',
                            }
                            exposure['flood_category'] = code_mapping.get(code, 'Unknown')
                        
                        # Store the numeric code for reference
                        if 'FLOOD_LEVEL_NUM' in flood_zone:
                            exposure['flood_code'] = float(flood_zone['FLOOD_LEVEL_NUM'])
                
                elif layer_name == 'landslide':
                    # Check landslide exposure
                    landslide_zones = gdf[gdf.contains(point)]
                    in_landslide = len(landslide_zones) > 0
                    exposure['in_landslide_zone'] = in_landslide
                    
                    if in_landslide and 'SUSCEPT' in gdf.columns:
                        suscept = landslide_zones['SUSCEPT'].iloc[0]
                        exposure['landslide_susceptibility'] = suscept
            
            exposure_data.append(exposure)
        
        exposure_df = pd.DataFrame(exposure_data)
        
        # Summary statistics
        print("\n" + "="*50)
        print("HAZARD EXPOSURE ANALYSIS")
        print("="*50)
        
        if 'in_flood_zone' in exposure_df.columns:
            flood_exposed = exposure_df['in_flood_zone'].sum()
            print(f"\nFlood Exposure:")
            print(f"  Nodes in flood zones: {flood_exposed}/{len(exposure_df)} ({flood_exposed/len(exposure_df)*100:.1f}%)")
            if 'flood_category' in exposure_df.columns:
                flood_categories = exposure_df['flood_category'].value_counts()
                print(f"  Flood category distribution:")
                for category, count in flood_categories.items():
                    print(f"    {category}: {count} nodes")
            if 'flood_code' in exposure_df.columns:
                code_counts = exposure_df['flood_code'].value_counts().sort_index()
                print(f"  Flood code distribution:")
                for code, count in code_counts.items():
                    print(f"    Code {code}: {count} nodes")
        
        if 'in_landslide_zone' in exposure_df.columns:
            landslide_exposed = exposure_df['in_landslide_zone'].sum()
            print(f"\nLandslide Exposure:")
            print(f"  Nodes in landslide zones: {landslide_exposed}/{len(exposure_df)} ({landslide_exposed/len(exposure_df)*100:.1f}%)")
            if 'landslide_susceptibility' in exposure_df.columns:
                suscept_counts = exposure_df['landslide_susceptibility'].value_counts()
                print(f"  Susceptibility distribution:")
                for suscept, count in suscept_counts.items():
                    print(f"    {suscept}: {count} nodes")
        
        # Calculate combined exposure
        exposure_df['any_hazard'] = exposure_df.get('in_flood_zone', False) | exposure_df.get('in_landslide_zone', False)
        total_exposed = exposure_df['any_hazard'].sum()
        print(f"\nOverall Hazard Exposure:")
        print(f"  Nodes in any hazard zone: {total_exposed}/{len(exposure_df)} ({total_exposed/len(exposure_df)*100:.1f}%)")
        
        return exposure_df
    
    def run_complete_pipeline(self, n_nodes=10, flood_path=None, landslide_path=None, avoid_hazards=False):
        """
        Run the complete pipeline with geographic alignment and save all plots.
        
        Parameters:
        -----------
        n_nodes : int
            Number of nodes to generate
        flood_path : str, optional
            Path to flood shapefile
        landslide_path : str, optional
            Path to landslide shapefile
        avoid_hazards : bool
            If True, try to avoid high hazard zones when generating nodes
        """
        print("="*70)
        print("COMPLETE GEOGRAPHICALLY ALIGNED DISASTER LOGISTICS PIPELINE")
        print("="*70)
        print()
        
        # Step 1: Load OSM network for specific municipality
        print("Step 1: Loading OSM network for municipality...")
        self.load_osm_network()
        print()
        
        # Step 2: Create and save road network visualization
        print("Step 2: Creating road network visualization...")
        self.visualize_road_network_only()
        print()
        
        # Step 3: Load hazard data with proper clipping
        print("Step 3: Loading and aligning hazard data...")
        self.load_hazards_with_alignment(
            flood_path=flood_path,
            landslide_path=landslide_path,
            clip_to_osm=True  # Clip hazards to OSM network area
        )
        print()
        
        # Step 4: Create and save hazards on network visualization
        print("Step 4: Creating hazards on network visualization...")
        self.visualize_hazards_on_network()
        print()
        
        # Step 5: Generate nodes with hazard awareness
        print("Step 5: Generating nodes on OSM network...")
        self.generate_nodes_in_osm_network(n_nodes, avoid_hazards=avoid_hazards)
        print()
        
        # Step 6: Create and save nodes on network visualization
        print("Step 6: Creating nodes on network visualization...")
        self.visualize_nodes_on_network()
        print()
        
        # Step 7: Create and save complete visualization
        print("Step 7: Creating complete visualization...")
        fig, ax = self.visualize_geographically_aligned_map(show_bbox=False, show_scale=True)
        print()
        
        # Step 8: Calculate hazard exposure
        print("Step 8: Analyzing hazard exposure...")
        exposure_df = self.calculate_node_hazard_exposure()
        print()
        
        # Add exposure summary to plot
        if 'any_hazard' in exposure_df.columns:
            total_exposed = exposure_df['any_hazard'].sum()
            ax.text(0.02, 0.98, f'Hazard exposure: {total_exposed}/{n_nodes} nodes ({total_exposed/n_nodes*100:.0f}%)',
                    transform=ax.transAxes, fontsize=10,
                    verticalalignment='top',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9, edgecolor='black'))
        
        plt.tight_layout()
        plt.savefig('04_complete_map.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("="*70)
        print("PIPELINE COMPLETE")
        print("="*70)
        print("\nSaved the following images:")
        print("1. 01_road_network.png - OSM road network only")
        print("2. 02_nodes_on_network.png - Generated nodes on road network")
        print("3. 03_hazards_on_network.png - Hazard data on road network")
        print("4. 04_complete_map.png - Complete map with all elements")
        print("\nKey improvements implemented:")
        print("1. Proper flood level categorization (0-0.5m, 0.5-1.5m, >1.5m)")
        print("2. Four separate visualizations saved")
        print("3. Comprehensive hazard exposure analysis")
        print("4. Accurate spatial alignment using actual coordinates")
        
        return exposure_df


# ==============================================================================
# MAIN EXECUTION - IMPROVED VERSION
# ==============================================================================

if __name__ == "__main__":
    """
    Main execution with geographic alignment.
    
    Key concept: Load OSM for La Trinidad municipality, 
    but load hazard data for Benguet province and clip to La Trinidad area.
    """
    
    print("\n" + "="*70)
    print("COMPLETE GEOGRAPHICALLY ALIGNED DISASTER LOGISTICS")
    print("Generating 4 separate visualizations with proper flood categorization")
    print("="*70 + "\n")
    
    # Initialize with municipality for OSM, province for hazards
    poc = GeoAlignedDisasterLogistics(
        osm_location=LOCATION,
        hazard_area="Benguet, Philippines"  # For reference only
    )
    
    # Run complete pipeline
    try:
        exposure = poc.run_complete_pipeline(
            n_nodes=20,
            flood_path=r'C:\Users\Admin\Desktop\School\thesis\NOAH API\data\Benguet_Flood_25year.shp',
            landslide_path=r'C:\Users\Admin\Desktop\School\thesis\NOAH API\data\Benguet_LandslideHazards.shp',
            avoid_hazards=False
        )
        
        # Display exposure statistics
        print("\n" + "="*60)
        print("EXPOSURE SUMMARY FOR LOGISTICS PLANNING")
        print("="*60)
        
        if 'in_flood_zone' in exposure.columns:
            flood_nodes = exposure[exposure['in_flood_zone']]
            if len(flood_nodes) > 0:
                print(f"\nNodes in flood zones ({len(flood_nodes)}):")
                for _, row in flood_nodes.iterrows():
                    if 'flood_category' in row:
                        code_info = f" (Code: {row['flood_code']})" if 'flood_code' in row else ""
                        print(f"  Node {row['node_id']}: {row['flood_category']}{code_info}")
        
        if 'in_landslide_zone' in exposure.columns:
            landslide_nodes = exposure[exposure['in_landslide_zone']]
            if len(landslide_nodes) > 0:
                print(f"\nNodes in landslide zones ({len(landslide_nodes)}):")
                for _, row in landslide_nodes.iterrows():
                    if 'landslide_susceptibility' in row:
                        print(f"  Node {row['node_id']}: {row['landslide_susceptibility']} susceptibility")
        
        safe_nodes = exposure[~exposure['any_hazard']] if 'any_hazard' in exposure.columns else pd.DataFrame()
        if len(safe_nodes) > 0:
            print(f"\nSafe nodes (no hazards, {len(safe_nodes)}):")
            for _, row in safe_nodes.head(10).iterrows():
                print(f"  Node {row['node_id']}: Safe for logistics operations")
        
    except Exception as e:
        print(f"\nError in pipeline: {e}")
        import traceback
        traceback.print_exc()
        print("\nTrying alternative approach with just OSM data...")
        
        # Alternative: Test with just OSM
        test_poc = GeoAlignedDisasterLogistics(
            osm_location=LOCATION
        )
        test_poc.load_osm_network()
        
        # Create road network visualization
        test_poc.visualize_road_network_only(filename='test_road_network.png')
        
        # Generate nodes
        test_poc.generate_nodes_in_osm_network(n_nodes=8)
        
        # Create nodes on network visualization
        test_poc.visualize_nodes_on_network(filename='test_nodes_on_network.png')
        
        # Show the plot
        fig, ax = test_poc.visualize_geographically_aligned_map(
            show_bbox=True, 
            show_scale=True,
            filename='test_complete_map.png'
        )
        plt.show()