import os 
import numpy as np

from tqdm import tqdm
from scipy.spatial import ConvexHull
from matplotlib import cm as CM

LIMITS={0:[(10, 60), (10, 60)],
         1:[(0, 80), (0, 80)],
         2:[(0, 60), (0, 60)],
         3:[(0, 80), (0, 90)]}

def read_shap_values(path_to_data):
    files = [os.path.join(path_to_data, f) for f in os.listdir(path_to_data)]
    for i, f in enumerate(files):
        data = np.load(f)
        x = data["X"] if i == 0 else np.append(x, data["X"], axis=0)
        y = data["y"] if i == 0 else np.append(y, data["y"], axis=0)
        shap_values = data["shap_values"] if i == 0 else np.append(shap_values,data["shap_values"], axis=0)
  
    data={}
    data["X"] = x
    data['y'] = y
    s_v = []
    for i in range(4):
        s_v.append(shap_values[:, 1000*i:1000*(i+1)])
        
    data["shap_values"] = np.transpose(np.array(s_v), (1, 0, 2))  # batch, dist, value
    return data


def compute_average_shap_value_mesh(path_to_data, absolute=True):
    data = read_shap_values(path_to_data)
    
    mean_z_values_across_sample = []
    std_z_values_across_sample = []
    masks = []
    for distr in range(4):
        x_mesh, y_mesh = np.meshgrid(np.linspace(np.min(data['X'][:, distr, :, 0]), 
                                           np.max(data['X'][:, distr, :, 0]), 100),
                                np.linspace(np.min(data['X'][:, distr, :, 1]), 
                                           np.max(data['X'][:, distr, :, 1]), 100))
        x_dist = (x_mesh[0, 1]-x_mesh[0,0])/2
        y_dist = (y_mesh[1,0]-y_mesh[0,0])/2
        means_value_by_samples = []
        for sample in tqdm(range(data['X'].shape[0])):
            mean_z_values = np.zeros(x_mesh.shape)
            shap_values = data['shap_values'][sample, :, : ]
            sign = np.sign(shap_values)
            shap_values = np.abs(shap_values)
            shap_values_norm = (shap_values-np.min(shap_values))/(np.max(shap_values)-np.min(shap_values))*100
            if not absolute:
                shap_values_norm = sign*shap_values_norm

            for i in range(x_mesh.shape[0]):
                for j in range(x_mesh.shape[1]):
                    mask = ((data['X'][sample, distr, :, 0]>=x_mesh[i, j]-x_dist) & 
                            (data['X'][sample, distr, :, 0]<x_mesh[i, j]+x_dist) &
                            (data['X'][sample, distr, :, 1]>=y_mesh[i, j]-y_dist) &
                            (data['X'][sample, distr, :, 1]<y_mesh[i, j]+y_dist))
                    v = np.mean(shap_values_norm[distr, mask])
                    mean_z_values[i, j] = v if not np.isnan(v) else 0
            means_value_by_samples.append(mean_z_values)
        means_value_by_samples = np.array(means_value_by_samples)
        
        mask = np.sum(means_value_by_samples==0, axis=0)/means_value_by_samples.shape[0]
        masks.append(mask)
        means = np.nanmean(means_value_by_samples, axis=0)
        means[mask>0.8] = np.nan
        
        stds = np.nanstd(means_value_by_samples, axis=0)
        stds[mask>0.8] = np.nan
        mean_z_values_across_sample.append(means)
        std_z_values_across_sample.append(stds)
    mean_z_values_across_sample = np.array(mean_z_values_across_sample)
    std_z_values_across_sample = np.array(std_z_values_across_sample)
    
    if absolute:
        mean_z_values_across_sample = (mean_z_values_across_sample-np.nanmin(mean_z_values_across_sample))/(np.nanmax(mean_z_values_across_sample)-np.nanmin(mean_z_values_across_sample))*100
            
    std_z_values_across_sample = (std_z_values_across_sample-np.nanmin(std_z_values_across_sample))/(np.nanmax(std_z_values_across_sample)-np.nanmin(std_z_values_across_sample))*100
    return mean_z_values_across_sample, std_z_values_across_sample


def plot_interpretability_maps_single(means, stds, means_na, fig, ax):
    titles =  ['Red blood cells', 'Platelets', 'White blood cells (basos)', 'White blood cells (perox)']

    
    for distr in range(4):
        distr_temp = means[distr, LIMITS[distr][0][0]:LIMITS[distr][0][1], LIMITS[distr][1][0]:LIMITS[distr][1][1]]
        if distr>1:
            distr_temp = distr_temp.T
        mask = np.where(~np.isnan(distr_temp))
        points = np.column_stack(mask)
        im = ax[0, distr].imshow(distr_temp, origin='lower', cmap=CM.YlGn, vmin=0, vmax=100)
        hull = ConvexHull(points)
        ax[0, distr].plot(points[hull.vertices, 1], points[hull.vertices, 0], color='lightgray', linestyle='--',lw=2)
            
        distr_temp = means_na[distr, LIMITS[distr][0][0]:LIMITS[distr][0][1], LIMITS[distr][1][0]:LIMITS[distr][1][1]]
        if distr>1:
            distr_temp = distr_temp.T
        mask = np.where(~np.isnan(distr_temp))
        points = np.column_stack(mask)
                                                                    
        im2 = ax[2, distr].imshow(distr_temp, origin='lower', cmap=CM.bwr, 
                                  vmin=-np.nanmax(np.abs(means_na[:, :, :])), 
                                  vmax=np.nanmax(np.abs(means_na[:, :, :])))
        hull = ConvexHull(points)
        ax[2, distr].plot(points[hull.vertices, 1], points[hull.vertices, 0], color='lightgray', linestyle='--',lw=2)
          
        ax[0, distr].set_xticks([])
        ax[0, distr].set_yticks([])
        ax[0,distr].set_title(f"{titles[distr]}")
        
        distr_temp = stds[distr, LIMITS[distr][0][0]:LIMITS[distr][0][1],LIMITS[distr][1][0]:LIMITS[distr][1][1]]
        if distr>1:
            distr_temp = distr_temp.T
        mask = np.where(~np.isnan(distr_temp))
        points = np.column_stack(mask)
        im1 = ax[1, distr].imshow(distr_temp, origin='lower', cmap=CM.YlGn, vmin=0, vmax=100)
        hull = ConvexHull(points)
        ax[1, distr].plot(points[hull.vertices, 1], points[hull.vertices, 0], color='lightgray', linestyle='--',lw=2)

        ax[1, distr].set_xticks([])
        ax[1, distr].set_yticks([])
        ax[2, distr].set_xticks([])
        ax[2, distr].set_yticks([])
        ax[1, distr].spines['right'].set_visible(False)
        ax[1, distr].spines['top'].set_visible(False)
        ax[2, distr].set_xlabel('Cell size (FSC)')
        ax[0, distr].set_title(f"{titles[distr]}")
        ax[0, distr].spines['right'].set_visible(False)
        ax[0, distr].spines['top'].set_visible(False)
        ax[2, distr].spines['right'].set_visible(False)
        ax[2, distr].spines['top'].set_visible(False)
    ax[0, 0].set_ylabel('Hemoglobin content (pg)')
    ax[0, 1].set_ylabel('Platelet content (SSC)')
    ax[0, 2].set_ylabel('Nuclear configuration (SSC)')
    ax[0, 3].set_ylabel('Cell size (FSC)')
    ax[2, 0].set_ylabel('Hemoglobin content (pg)')
    ax[2, 1].set_ylabel('Platelet content (SSC)')
    ax[2, 2].set_ylabel('Nuclear configuration (SSC)')
    ax[2, 3].set_ylabel('Cell size (FSC)')
    ax[2, 0].set_xlabel('Volume (fL)')
    ax[1, 0].set_ylabel('Hemoglobin content (pg)')
    ax[1, 1].set_ylabel('Platelet content (SSC)')
    ax[1, 2].set_ylabel('Nuclear configuration (SSC)')
    ax[2, 3].set_xlabel('Peroxidase activity (SSC)')
    ax[1, 3].set_ylabel('Cell size (FSC)')
    ax[2, 2].set_xlabel('Nuclear size (FSC)')

    return im, im2

def _plot_absolute(means_na, fig, ax, i, m, hulls):
    titles =  ['RBC', 'PLT+RBC', 'BASOS', 'PEROX']
   
    for distr in range(4):
        if distr>1:
            data = means_na[distr, LIMITS[distr][0][0]:LIMITS[distr][0][1],
                                                  LIMITS[distr][1][0]:LIMITS[distr][1][1]].T
            
        else:
            data = means_na[distr,LIMITS[distr][0][0]:LIMITS[distr][0][1],
                                                  LIMITS[distr][1][0]:LIMITS[distr][1][1]]
        mask = np.where(~np.isnan(data))
        im2 = ax[distr].imshow(data, 
                                origin='lower', cmap=CM.bwr,  vmin=-np.nanmax(np.abs(means_na[:, :, :])), 
                                      vmax=np.nanmax(np.abs(means_na[:, :, :])))
        ax[distr].plot(hulls[distr][0][hulls[distr][1].vertices, 1], 
                       hulls[distr][0][hulls[distr][1].vertices, 0],
                       color='lightgray', lw=1, linestyle='--',)        
        ax[distr].set_xticks([])
        ax[distr].set_yticks([])
        ax[distr].spines['right'].set_visible(False)
        ax[distr].spines['top'].set_visible(False)
        ax[distr].set_title(titles[distr])    
    return im2

def plot_interpretability_maps_all(meshes, fig, ax):
    markers = ['Hematocrit', 'Hemoglobin', 'Red cell count', 'Platelet count', 'White cell count']
    hulls = []
    distr_data = []
    for distr in range(4):
        distr_temp = None
        for k, v in meshes.items():
            means_na = v[1]
            if distr>1:
                data = means_na[distr, LIMITS[distr][0][0]:LIMITS[distr][0][1],
                                                  LIMITS[distr][1][0]:LIMITS[distr][1][1]].T
            else:
                data = means_na[distr,LIMITS[distr][0][0]:LIMITS[distr][0][1],
                                                      LIMITS[distr][1][0]:LIMITS[distr][1][1]]
            if distr_temp is None:
                    distr_temp = data
            else:
                s = np.stack((distr_temp, data))
                mask = np.where(np.isnan(distr_temp)&np.isnan(data))
                distr_temp = np.nansum(s, axis=0)
                distr_temp[mask]=np.nan
        mask = np.where(~np.isnan(distr_temp))
        points = np.column_stack(mask)
        hull = ConvexHull(points)
        hulls.append([points,hull])
    
    for i, (k, v) in enumerate(meshes.items()):
        im1 = _plot_absolute(v[1], fig, ax[:, i], i, markers[i], hulls)
