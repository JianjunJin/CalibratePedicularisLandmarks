import numpy as np
from find_bottom_points import natural_resample


def _as_3d_point(p, group_id=None, label="point"):
    # safety check: this  must always produce 3D xyz points
    # if anything becomes 1D/2D/object-like, fail early
    # this indicates an invalid value was produced and added to the centerline list
    arr = np.asarray(p, dtype=float).reshape(-1)
    if arr.size != 3:
        where = f" (Group {group_id})" if group_id is not None else ""
        raise ValueError(
            f"{label} is not 3D{where}. Got shape {np.asarray(p).shape}, value={p}"
    )
    return arr
    # this code enforces that every point is a valid 3D (X, Y, Z) coordinate


def centerlineviamidpoints(manual_df, shape, shape_kdtree, num_steps=30):
    """My Idea here is to take the midpoints of the auxilary landmarks and to
    treat them as a cone therefore i can run it through the center and verify
    it is the centerline later on.
    """

    tube_df = manual_df[manual_df['Location'] == 'tube']
    #filters csv for where location is tube

    group_ids = sorted(tube_df['Group_ID'].unique())  # each group id is a slice along the tube to make the plane
    centerline_points = []

    for group_id in group_ids:
        group = tube_df[tube_df["Group_ID"] == group_id]
        # group is all rows with the same group id so each group can be processed seperately

        types = group["Type"].values
        # extracts all type column values for the group
        has_top = any("top" in t for t in types)
        has_bottom = any("bottom" in t for t in types)
        has_left = any("left" in t for t in types)
        has_right = any("right" in t for t in types)
        # checks which types are present in the group

        if has_top and has_bottom:
            top_row = group[group["Type"].str.contains("top")]
            bottom_row = group[group["Type"].str.contains("bottom")]
            # Filter the group to get the row with "top" and the row with "bottom"

            if len(top_row) > 0 and len(bottom_row) > 0:
                # confirm data exists or is usable

                # convert rows to 3D coordinates (averaging supports multiple matches)
                top = top_row[['X', 'Y', 'Z']].to_numpy(dtype=float).mean(axis=0)
                bottom = bottom_row[['X', 'Y', 'Z']].to_numpy(dtype=float).mean(axis=0)

                center = (top + bottom) / 2.0
                # midpoint between top and bottom

                centerline_points.append(_as_3d_point(center, group_id=group_id, label="tube center"))
                # add center point to list

        elif has_left and has_right:
            top_row = group[group["Type"].str.contains("top")]
            left_row = group[group["Type"].str.contains("left")]
            right_row = group[group["Type"].str.contains("right")]
            # get top, left, right rows

            if len(top_row) > 0 and len(left_row) > 0 and len(right_row) > 0:
                top = top_row[['X', 'Y', 'Z']].to_numpy(dtype=float).mean(axis=0)
                left = left_row[['X', 'Y', 'Z']].to_numpy(dtype=float).mean(axis=0)
                right = right_row[['X', 'Y', 'Z']].to_numpy(dtype=float).mean(axis=0)
                # convert rows to 3d coordinates again

                base_center = (left + right) / 2.0
                # midpoint of left right line
                rough_center = (top + base_center) / 2.0
                # midpoint of top and base line for center
                cone_height = np.linalg.norm(top - base_center)
                # distance from top and base

                local_idx = shape_kdtree.query_ball_point(rough_center, r=cone_height)
                # find nearby mesh points within cone height radius

                if len(local_idx) > 0:
                    # use numeric xyz coordinates from the mesh (coords), not vertex objects
                    local_points = shape.vertices.coords[local_idx]
                    true_center = np.mean(local_points, axis=0)
                    # average nearby points for true center

                    centerline_points.append(_as_3d_point(true_center, group_id=group_id, label="tube true_center"))
                else:
                    centerline_points.append(_as_3d_point(rough_center, group_id=group_id, label="tube rough_center"))
                    # if no nearby points, use rough center

        else:
            #  Instead of skipping unknown structures, use ALL available points in the group
            xyz_points = group[['X', 'Y', 'Z']].to_numpy(dtype=float)
            center = np.mean(xyz_points, axis=0)
            centerline_points.append(_as_3d_point(center, group_id=group_id, label="tube fallback center"))
            # now even if top/bottom or left/right missing, we still use the group's data

    # convert list to numpy array
    # enforce a clean (N,3) float array (prevents object/ragged arrays)
    centerline_points = np.vstack([_as_3d_point(p, label="tube centerline_points element") for p in centerline_points])

    final_centerline = natural_resample(centerline_points, num_points=num_steps)
    # resample centerline evenly
    # numpy arrays turn a list of points of numpy arrays into a 2d numpy array
    return final_centerline


def sample_slice_evenly(slice_points, num_points=20):
    """Convert messy intersection points into evenly-spaced landmarks."""
    import numpy as np

    if len(slice_points) < 3:
        return None

    # Convert to numpy array if not already
    slice_points = np.array(slice_points)

    # Find the center of this slice
    center = np.mean(slice_points, axis=0)

    # Calculate angle of each point relative to center
    angles = []
    for point in slice_points:
        vec = point - center
        # Calculate angle in the XZ plane (assuming tube runs along Y)
        angle = np.arctan2(vec[2], vec[0])  # Use X and Z for circular ordering
        angles.append(angle)

    # Sort points by angle
    sorted_indices = np.argsort(angles)
    sorted_points = slice_points[sorted_indices]

    # Create a smooth closed curve through these points
    from find_bottom_points import natural_resample
    smooth_curve = natural_resample(sorted_points, num_points=num_points, closed=True)

    return smooth_curve


def generate_perpendicular_slices(centerline, shape, triangle_plane_intersection_func):
    """
    Create perpendicular planes and find mesh intersections.

    Parameters:
        triangle_plane_intersection_func: Function to find plane-triangle intersections
                                          (passed to avoid circular import)
    """

    all_slice_points = []
    #Store all the intersection points for each slice
    #Each slice will become a list of points forming a circle/perimeter

    # Loop through centerline points
    for i in range(1, len(centerline) - 1):
        current_point = centerline[i]
        #current iteration/centerline point

        # Calculate the direction of the centerline at this point
        prev_point = centerline[i - 1]
        next_point = centerline[i + 1]
        direction = next_point - prev_point
        direction = direction / np.linalg.norm(direction)
        #Find tangent direction by looking at neighbors, the plane must be perpendicular to this direction

        # Find two perpendicular vectors to define the plane
        #Any vector that's perpendicular to direction
        if abs(direction[0]) < 0.9:
            perp1 = np.cross(direction, [1, 0, 0])
        else:
            perp1 = np.cross(direction, [0, 1, 0])
        perp1 = perp1 / np.linalg.norm(perp1)
        #  Create first perpendicular vector using cross product
        # Cross product of two vectors gives a perpendicular vector # Example: cross([0,0,1], [1,0,0]) = [0,1,0]

        perp2 = np.cross(direction, perp1)
        perp2 = perp2 / np.linalg.norm(perp2)
        #Create second perpendicular vector
        #Need 2 perpendicular vectors to fully define a plane

        # Define the plane using 3 points (required by triangle_plane_intersection)
        plane_points = np.array([
            current_point,
            current_point + perp1,
            current_point + perp2
        ])
        #Create 3 points that lie on the plane
        #triangle_plane_intersection function needs 3 points to define plane
        #If current=[1,2,3], perp1=[1,0,0], perp2=[0,1,0]
        #plane_points = [[1,2,3], [2,2,3], [1,3,3]]

        # Find all triangles that intersect this plane
        slice_points = []
        for face in shape.faces.vertex_ids:
            triangle = shape.vertices.coords[face]
            #Get the 3 vertices of each triangle in the mesh
            #Need to check each triangle for intersection with our plane

            intersections = triangle_plane_intersection_func(plane_points, triangle)
            #Find where this triangle crosses the plane
            #Collecting all intersections gives the cross-section outline #exists in find_planes.py

            if intersections and len(intersections) > 0:
                slice_points.extend(intersections)
                #Add intersection points to this slice's list
                #Building up the perimeter of the cross-section

        if len(slice_points) > 0:
            all_slice_points.append(np.array(slice_points))
            #Save this slice's points
            #Each element is one complete cross-section
            # return all_slice_points
            # # Return list of slices
            # Each slice is an array of points forming the tube's perimeter at that location

    # return list of slices so downstream code can use it
    return all_slice_points


def centerline_for_galea(manual_df, shape, shape_kdtree, num_steps=30):
    # Similar to centerlineviamidpoints but with different logic for finding center points
    # Could use a combination of top/bottom and left/right if available, or just one if not
    galea_df= manual_df[manual_df['Location'] == 'galea'] #(filters csv for where location is galea)

    galea_group_ids= sorted(galea_df['Group_ID'].unique())  #  
    galea_centerline_points = []

    for i in galea_group_ids:
        group= galea_df[galea_df["Group_ID"] == i]  # group is all rows with the same group id so each group can be processed seperately
        types= group["Type"].values  #checks what type it is (top, bottom etc.)

        has_top = any("top" in t for t in types)
        has_bottom = any("bottom" in t for t in types)
        has_left = any("left" in t for t in types)
        has_right = any("right" in t for t in types)
        # checks which types are present in the group

        if has_top and has_bottom:
            top_row = group[group["Type"].str.contains("top")]
            bottom_row = group[group["Type"].str.contains("bottom")]
            # Filter the group to get the row with "top" and the row with "bottom"

            if len(top_row) > 0 and len(bottom_row) > 0:
                # confirm data exists or is usable

                top = top_row[['X', 'Y', 'Z']].to_numpy(dtype=float).mean(axis=0)
                bottom = bottom_row[['X', 'Y', 'Z']].to_numpy(dtype=float).mean(axis=0)
                # convert rows to 3D coordinates

                center = (top + bottom) / 2.0
                # midpoint between top and bottom

                galea_centerline_points.append(_as_3d_point(center, group_id=i, label="galea center"))
                # add center point to list

        elif has_left and has_right:
            top_row = group[group["Type"].str.contains("top")]
            left_row = group[group["Type"].str.contains("left")]
            right_row = group[group["Type"].str.contains("right")]
            # get top, left, right rows

            if len(top_row) > 0 and len(left_row) > 0 and len(right_row) > 0:
                top = top_row[['X', 'Y', 'Z']].to_numpy(dtype=float).mean(axis=0)
                left = left_row[['X', 'Y', 'Z']].to_numpy(dtype=float).mean(axis=0)
                right = right_row[['X', 'Y', 'Z']].to_numpy(dtype=float).mean(axis=0)
                # convert rows to 3d coordinates again

                base_center = (left + right) / 2.0
                # midpoint of left right line
                rough_center = (top + base_center) / 2.0
                # midpoint of top and base line for center
                cone_height = np.linalg.norm(top - base_center)
                # distance from top and base

                local_idx = shape_kdtree.query_ball_point(rough_center, r=cone_height)
                # find nearby mesh points within cone height radius

                if len(local_idx) > 0:
                    local_points = shape.vertices.coords[local_idx]
                    # use numeric xyz coordinates from the mesh (coords), not vertex objects

                    true_center = np.mean(local_points, axis=0)
                    # average nearby points for true center

                    galea_centerline_points.append(_as_3d_point(true_center, group_id=i, label="galea true_center"))
                else:
                    galea_centerline_points.append(_as_3d_point(rough_center, group_id=i, label="galea rough_center"))
                    # if no nearby points, use rough center

        else:
            # Instead of skipping unknown structures, use ALL available points in the group
            xyz_points = group[['X', 'Y', 'Z']].to_numpy(dtype=float)
            center = np.mean(xyz_points, axis=0)
            galea_centerline_points.append(_as_3d_point(center, group_id=i, label="galea fallback center"))

    galea_centerline_points = np.vstack([_as_3d_point(p, label="galea centerline_points element") for p in galea_centerline_points])
    # convert list to numpy array

    final_centerline = natural_resample(galea_centerline_points, num_points=num_steps)
    #  # resample centerline evenly
    # numpy arrays turn a list of points of numpy arrays into a 2d numpy array
    return final_centerline