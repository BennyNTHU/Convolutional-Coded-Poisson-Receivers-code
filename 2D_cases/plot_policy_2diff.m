clear; close all; clc;

%%%%%%%%%%%%%%%%%%%%% Parameters you may tune %%%%%%%%%%%%%%%%%%
is_regular = false; % Choose degree distribution
maxG = 1; % Theoretically possible upper bound. For example, for D-fold ALOHA, it is D
delta = 0.01; % step size of G
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

G_array = gpuArray(0:delta:maxG);
[G1, G2] = meshgrid(G_array, G_array); % Generate a grid of points

% filenames
if (is_regular == true)
    w1_filename = './regular_data/regular_w=1_L=40.mat';
    w2_filename = './regular_data/regular_w=2_L=40.mat';
    w3_filename = './regular_data/regular_w=3_L=40.mat';
    w4_filename = './regular_data/regular_w=4_L=40.mat';
    class1_save_filename = './stability_region/class1_regular.fig';
    class2_save_filename = './stability_region/class2_regular.fig';
else
    w1_filename = './2_diff_dist_data/2diff_w=1_L=40.mat';
    w2_filename = './2_diff_dist_data/2diff_w=2_L=40.mat';
    w3_filename = './2_diff_dist_data/2diff_w=3_L=40.mat';
    w4_filename = './2_diff_dist_data/2diff_w=4_L=40.mat';
    class1_save_filename = './stability_region/class1_2diff.fig';
    class2_save_filename = './stability_region/class2_2diff.fig';
end

%plot the stability regions of class 1 users
figure(1)
hold on
title('The stability region of the spatially coupled IRSA system')

% The boundary of stability region
load(w1_filename);
contour(G_array,G_array,p1(:,:,1,3),[0 threshold],'Color','#87CEFA','linestyle','--','LineWidth',1.5)
contour(G_array,G_array,p1(:,:,2,3),[0 threshold],'Color','#FFB6C1','linestyle','--','LineWidth',1.5)

load(w2_filename);
contour(G_array,G_array,p1(:,:,1,3),[0 threshold],'Color','#00BFFF','linestyle','--','LineWidth',1.5)
contour(G_array,G_array,p1(:,:,2,3),[0 threshold],'Color','#FF82AB','linestyle','--','LineWidth',1.5)

load(w3_filename);
contour(G_array,G_array,p1(:,:,1,3),[0 threshold],'Color','#1874CD','linestyle','--','LineWidth',1.5)
contour(G_array,G_array,p1(:,:,2,3),[0 threshold],'Color','#CD2626','linestyle','--','LineWidth',1.5)

load(w4_filename);
contour(G_array,G_array,p1(:,:,1,3),[0 threshold],'Color','#27408B','linestyle','--','LineWidth',1.5) 
contour(G_array,G_array,p1(:,:,2,3),[0 threshold],'Color','#8B1A1A','linestyle','--','LineWidth',1.5) 

% outer bounds
if (is_regular == true)
    f1 = @(G1,G2) G1+G2+exp(-G1.*5-G2*5)-1; % policy 1
    f2 = @(G1,G2) G1+G2+0.5*(exp(-G1.*5) + exp(-G1.*5-2*G2*5))-1; % policy 2
    f3 = @(G1,G2) G2-0.5+0.5*exp(-2*G2*5); % policy 2
else
    % outer bounds 
    f1 = @(G1,G2) G1+G2+exp(-G1.*5-G2*2.9796)-1; % policy 1
    f2 = @(G1,G2) G1+G2+0.5*(exp(-G1.*5) + exp(-G1.*5-2*G2*2.9796))-1; % policy 2
    f3 = @(G1,G2) G2-0.5+0.5*exp(-2*G2*2.9796); % policy 2
end

% Evaluate the implicit functions at each point in the grid
Z1 = f1(G1, G2);  
Z2 = f2(G1, G2);
Z3 = f3(G1, G2);

% Find the points where functions are less than or equal to zero
region_policy1 = (Z1 <= 0);
region_policy2 = (Z2 <= 0) & (Z3 <= 0);

% Plot the region under the outer bounds
contourf(G1, G2, region_policy1, [0 1], 'FaceAlpha', 0.5, 'LineColor', 'none');
colormap([1 1 1; 0.5 0.5 0.5]);
contourf(G1, G2, region_policy2, [0 1], 'FaceAlpha', 0.5, 'LineColor', 'none');
colormap([1 1 1; 0.7 0.7 0.7]);

% Legends
h1 = plot(NaN, '--','Color','#87CEFA','LineWidth',1.5);
h2 = plot(NaN, '--','Color','#FFB6C1','LineWidth',1.5);
h3 = plot(NaN, '--','Color','#00BFFF','LineWidth',1.5);
h4 = plot(NaN, '--','Color','#FF82AB','LineWidth',1.5);
h5 = plot(NaN, '--','Color','#1874CD','LineWidth',1.5);
h6 = plot(NaN, '--','Color','#CD2626','LineWidth',1.5);
h7 = plot(NaN, '--','Color','#27408B','LineWidth',1.5); % green
h8 = plot(NaN, '--','Color','#8B1A1A','LineWidth',1.5); % green
legend([h1 h3 h5 h7 h2 h4 h6 h8], ...
    'w=1, policy 1', 'w=2, policy 1', ...
    'w=3, policy 1', 'w=4, policy 1', ...
    'w=1, policy 2', 'w=2, policy 2', ...
    'w=3, policy 2', 'w=4, policy 2', ...
    'Location', 'northeast'); % Change the location

% Plot settings
xlabel('G_1')
ylabel('G_2')
axis([0 1 0 1])
grid on
savefig(class1_save_filename)

% plot the stability regions of class 2 users
figure(2)
hold on
title('The stability region of the spatially coupled IRSA system')

% The boundary of stability region
load(w1_filename);
contour(G_array,G_array,p2(:,:,1,3),[0 threshold],'Color','#87CEFA','linestyle','--','LineWidth',1.5)
contour(G_array,G_array,p2(:,:,2,3),[0 threshold],'Color','#FFB6C1','linestyle','--','LineWidth',1.5)

load(w2_filename);
contour(G_array,G_array,p2(:,:,1,3),[0 threshold],'Color','#00BFFF','linestyle','--','LineWidth',1.5)
contour(G_array,G_array,p2(:,:,2,3),[0 threshold],'Color','#FF82AB','linestyle','--','LineWidth',1.5)

load(w3_filename);
contour(G_array,G_array,p2(:,:,1,3),[0 threshold],'Color','#1874CD','linestyle','--','LineWidth',1.5)
contour(G_array,G_array,p2(:,:,2,3),[0 threshold],'Color','#CD2626','linestyle','--','LineWidth',1.5)

load(w4_filename);
contour(G_array,G_array,p2(:,:,1,3),[0 threshold],'Color','#27408B','linestyle','--','LineWidth',1.5) 
contour(G_array,G_array,p2(:,:,2,3),[0 threshold],'Color','#8B1A1A','linestyle','--','LineWidth',1.5) 

% outer bounds
if (is_regular == true)
    f1 = @(G1,G2) G1+G2+exp(-G1.*5-G2*5)-1; % policy 1
    f2 = @(G1,G2) G1+G2+0.5*(exp(-G1.*5) + exp(-G1.*5-2*G2*5))-1; % policy 2
    f3 = @(G1,G2) G2-0.5+0.5*exp(-2*G2*5); % policy 2
else
    % outer bounds 
    f1 = @(G1,G2) G1+G2+exp(-G1.*5-G2*2.9796)-1; % policy 1
    f2 = @(G1,G2) G1+G2+0.5*(exp(-G1.*5) + exp(-G1.*5-2*G2*2.9796))-1; % policy 2
    f3 = @(G1,G2) G2-0.5+0.5*exp(-2*G2*2.9796); % policy 2
end

% Evaluate the implicit functions at each point in the grid
Z1 = f1(G1, G2);  
Z2 = f2(G1, G2);
Z3 = f3(G1, G2);

% Find the points where functions are less than or equal to zero
region_policy1 = (Z1 <= 0);
region_policy2 = (Z2 <= 0) & (Z3 <= 0);

% Plot the region under the outer bounds
contourf(G1, G2, region_policy1, [0 1], 'FaceAlpha', 0.5, 'LineColor', 'none');
colormap([1 1 1; 0.5 0.5 0.5]);
contourf(G1, G2, region_policy2, [0 1], 'FaceAlpha', 0.5, 'LineColor', 'none');
colormap([1 1 1; 0.7 0.7 0.7]);

% Legends
h1 = plot(NaN, '--','Color','#87CEFA','LineWidth',1.5);
h2 = plot(NaN, '--','Color','#FFB6C1','LineWidth',1.5);
h3 = plot(NaN, '--','Color','#00BFFF','LineWidth',1.5);
h4 = plot(NaN, '--','Color','#FF82AB','LineWidth',1.5);
h5 = plot(NaN, '--','Color','#1874CD','LineWidth',1.5);
h6 = plot(NaN, '--','Color','#CD2626','LineWidth',1.5);
h7 = plot(NaN, '--','Color','#27408B','LineWidth',1.5); % green
h8 = plot(NaN, '--','Color','#8B1A1A','LineWidth',1.5); % green
legend([h1 h3 h5 h7 h2 h4 h6 h8], ...
    'w=1, policy 1', 'w=2, policy 1', ...
    'w=3, policy 1', 'w=4, policy 1', ...
    'w=1, policy 2', 'w=2, policy 2', ...
    'w=3, policy 2', 'w=4, policy 2', ...
    'Location', 'northeast'); % Change the location

% Plot settings
xlabel('G_1')
ylabel('G_2')
axis([0 1 0 1])
grid on
savefig(class2_save_filename)
