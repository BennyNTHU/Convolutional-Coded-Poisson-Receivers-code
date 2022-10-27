clear; close all; clc;

% Filename
w1_filename = './conventional/stability_multi_receiver_delta3_i500_p.mat';
w2_filename = './2_diff_dist_data/stability_multi_receiver_w=2_L=40.mat';
w3_filename = './2_diff_dist_data/stability_multi_receiver_w=3_L=40.mat';
w4_filename = './2_diff_dist_data/stability_multi_receiver_w=4_L=40.mat';
class1_save_filename = 'class1_2diff.fig';
class2_save_filename = 'class2_2diff.fig';

% num_of_class: decide the number of different class of traffic
num_of_class = 2;
num_of_receiver = 2;

% Compute the excess degree distributions of these two classes
% normalization to 1

delta = 0.001; % step size of G
% the range of G1 and G2
%the array of normalized poisson offered load
G_array = gpuArray(0:delta:1);

threshold = 10^-5; % if p<=threshold then we consider p=0
r11 = gpuArray([0.5 0.5].'); 
r21 = gpuArray([0.5 0].'); 

%plot the stability regions of class 1 users if p is 0 then the G=(G1,G2)
%is stable
figure(1)
% The boundary of stability region
hold on
load(w2_filename);
contour(G_array,G_array,p1(:,:,1,3),[0 threshold],'Color','blue','linestyle','--','LineWidth',2)
contour(G_array,G_array,p1(:,:,2,3),[0 threshold],'Color','blue','linestyle',':','LineWidth',2)

load(w3_filename);
contour(G_array,G_array,p1(:,:,1,3),[0 threshold],'Color','red','linestyle','--','LineWidth',2)
contour(G_array,G_array,p1(:,:,2,3),[0 threshold],'Color','red','linestyle',':','LineWidth',2)

load(w4_filename);
contour(G_array,G_array,p1(:,:,1,3),[0 threshold],'Color','green','linestyle','--','LineWidth',2)
contour(G_array,G_array,p1(:,:,2,3),[0 threshold],'Color','green','linestyle',':','LineWidth',2)

load(w1_filename);
contour(G_array,G_array,p1(:,:,3),[0 threshold],'Color','black','linestyle','--','LineWidth',2)
contour(G_array,G_array,p1(:,:,2),[0 threshold],'Color','black','linestyle',':','LineWidth',2)

% Legends
h1 = plot(NaN, '--','Color','blue','LineWidth',2);
h2 = plot(NaN, ':','Color','blue','LineWidth',2);
h3 = plot(NaN, '--','Color','red','LineWidth',2);
h4 = plot(NaN, ':','Color','red','LineWidth',2);
h5 = plot(NaN, '--','Color','green','LineWidth',2);
h6 = plot(NaN, ':','Color','green','LineWidth',2);
h7 = plot(NaN, '--','Color','black','LineWidth',2);
h8 = plot(NaN, ':','Color','black','LineWidth',2);
legend([h1 h2 h3 h4 h5 h6 h7 h8], 'w=2, policy 1', 'w=2, policy 2', 'w=3, policy 1', 'w=3, policy 2', 'w=4, policy 1', 'w=4, policy 2', 'w=1, policy 2', 'w=1, policy 1');

% Plot settings
xlabel('G_1')
ylabel('G_2')
axis([0 1 0 1])
grid on
savefig(class1_save_filename)

%plot the stability regions of class 2 users if p is 0 then the G=(G1,G2)
%is stable
figure(2)
% The boundary of stability region
hold on
load(w2_filename);
contour(G_array,G_array,p2(:,:,1,3),[0 threshold],'Color','blue','linestyle','--','LineWidth',2)
contour(G_array,G_array,p2(:,:,2,3),[0 threshold],'Color','blue','linestyle',':','LineWidth',2)

load(w3_filename);
contour(G_array,G_array,p2(:,:,1,3),[0 threshold],'Color','red','linestyle','--','LineWidth',2)
contour(G_array,G_array,p2(:,:,2,3),[0 threshold],'Color','red','linestyle',':','LineWidth',2)

load(w4_filename);
contour(G_array,G_array,p2(:,:,1,3),[0 threshold],'Color','green','linestyle','--','LineWidth',2)
contour(G_array,G_array,p2(:,:,2,3),[0 threshold],'Color','green','linestyle',':','LineWidth',2)

load(w1_filename);
contour(G_array,G_array,p2(:,:,3),[0 threshold],'Color','black','linestyle','--','LineWidth',2)
contour(G_array,G_array,p2(:,:,2),[0 threshold],'Color','black','linestyle',':','LineWidth',2)

% Legends
h1 = plot(NaN, '--','Color','blue','LineWidth',2);
h2 = plot(NaN, ':','Color','blue','LineWidth',2);
h3 = plot(NaN, '--','Color','red','LineWidth',2);
h4 = plot(NaN, ':','Color','red','LineWidth',2);
h5 = plot(NaN, '--','Color','green','LineWidth',2);
h6 = plot(NaN, ':','Color','green','LineWidth',2);
h7 = plot(NaN, '--','Color','black','LineWidth',2);
h8 = plot(NaN, ':','Color','black','LineWidth',2);
legend([h1 h2 h3 h4 h5 h6 h7 h8], 'w=2, policy 1', 'w=2, policy 2', 'w=3, policy 1', 'w=3, policy 2', 'w=4, policy 1', 'w=4, policy 2', 'w=1, policy 2', 'w=1, policy 1');

% Plot settings
xlabel('G_1')
ylabel('G_2')
axis([0 1 0 1])
grid on
savefig(class2_save_filename)