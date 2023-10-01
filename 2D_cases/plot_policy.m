clear; close all; clc;

% Filename
w1_filename = './regular_data/regular_i500_p.mat';
w2_filename = './regular_data/regular_w=2_L=40.mat';
w3_filename = './regular_data/regular_w=3_L=40.mat';
w4_filename = './regular_data/regular_w=4_L=40.mat';
% w5_filename = './regular_data/regular_w=5_L=40.mat';
% w6_filename = './regular_data/regular_w=6_L=40.mat';
class1_save_filename = './stability_region/class1_regular.fig';
class2_save_filename = './stability_region/class2_regular.fig';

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
contour(G_array,G_array,p1(:,:,1,3),[0 threshold],'Color','blue','linestyle','--','LineWidth',1)
contour(G_array,G_array,p1(:,:,2,3),[0 threshold],'Color','blue','linestyle',':','LineWidth',1)

load(w3_filename);
contour(G_array,G_array,p1(:,:,1,3),[0 threshold],'Color','red','linestyle','--','LineWidth',1)
contour(G_array,G_array,p1(:,:,2,3),[0 threshold],'Color','red','linestyle',':','LineWidth',1)

load(w4_filename);
contour(G_array,G_array,p1(:,:,1,3),[0 threshold],'Color','green','linestyle','--','LineWidth',1)
contour(G_array,G_array,p1(:,:,2,3),[0 threshold],'Color','green','linestyle',':','LineWidth',1)

% load(w5_filename);
% contour(G_array,G_array,p1(:,:,1,3),[0 threshold],'Color','magenta','linestyle','--','LineWidth',1)
% contour(G_array,G_array,p1(:,:,2,3),[0 threshold],'Color','magenta','linestyle',':','LineWidth',1)
% 
% load(w6_filename);
% contour(G_array,G_array,p1(:,:,1,3),[0 threshold],'Color','yellow','linestyle','--','LineWidth',1)
% contour(G_array,G_array,p1(:,:,2,3),[0 threshold],'Color','yellow','linestyle',':','LineWidth',1)

load(w1_filename);
contour(G_array,G_array,p1(:,:,3),[0 threshold],'Color','cyan','linestyle',':','LineWidth',1)
contour(G_array,G_array,p1(:,:,2),[0 threshold],'Color','cyan','linestyle','--','LineWidth',1)

% Plot outer bounds
f1 = @(G1,G2) G1+exp(-G1.*5)-1;
fimplicit(f1, [0 1.2 0 1.2], '-k','LineWidth',1)
f2 = @(G1,G2) G2+exp(-G2.*5)-1;
fimplicit(f2, [0 1.2 0 1.2], '-k','LineWidth',1)
f3 = @(G1,G2) G1+G2-2+exp(-(G1.*5+G2.*5)).*(2.+G1.*5+G2.*5);
fimplicit(f3, [0 1.2 0 1.2], '-k','LineWidth',1)

% Legends
h1 = plot(NaN, '--','Color','blue','LineWidth',1);
h2 = plot(NaN, ':','Color','blue','LineWidth',1);
h3 = plot(NaN, '--','Color','red','LineWidth',1);
h4 = plot(NaN, ':','Color','red','LineWidth',1);
h5 = plot(NaN, '--','Color','green','LineWidth',1);
h6 = plot(NaN, ':','Color','green','LineWidth',1);
% h7 = plot(NaN, '--','Color','magenta','LineWidth',1);
% h8 = plot(NaN, ':','Color','magenta','LineWidth',1);
% h9 = plot(NaN, '--','Color','yellow','LineWidth',1);
% h10 = plot(NaN, ':','Color','yellow','LineWidth',1);
h11 = plot(NaN, '--','Color','cyan','LineWidth',1);
h12 = plot(NaN, ':','Color','cyan','LineWidth',1);
% legend([h11 h12 h1 h2 h3 h4 h5 h6 h7 h8 h9 h10], ...
%     'w=1, policy 2', 'w=1, policy 1', ...
%     'w=2, policy 1', 'w=2, policy 2', ...
%     'w=3, policy 1', 'w=3, policy 2', ...
%     'w=4, policy 1', 'w=4, policy 2', ...
%     'w=5, policy 1', 'w=5, policy 2', ...
%     'w=6, policy 1', 'w=6, policy 2');
legend([h11 h12 h1 h2 h3 h4 h5 h6], ...
    'w=1, policy 1', 'w=1, policy 2', ...
    'w=2, policy 1', 'w=2, policy 2', ...
    'w=3, policy 1', 'w=3, policy 2', ...
    'w=4, policy 1', 'w=4, policy 2');

% Plot settings
xlabel('G_1')
ylabel('G_2')
axis([0 1.2 0 1.2])
grid on
savefig(class1_save_filename)

%plot the stability regions of class 2 users if p is 0 then the G=(G1,G2)
%is stable
figure(2)
% The boundary of stability region
hold on
load(w2_filename);
contour(G_array,G_array,p2(:,:,1,3),[0 threshold],'Color','blue','linestyle','--','LineWidth',1)
contour(G_array,G_array,p2(:,:,2,3),[0 threshold],'Color','blue','linestyle',':','LineWidth',1)

load(w3_filename);
contour(G_array,G_array,p2(:,:,1,3),[0 threshold],'Color','red','linestyle','--','LineWidth',1)
contour(G_array,G_array,p2(:,:,2,3),[0 threshold],'Color','red','linestyle',':','LineWidth',1)

load(w4_filename);
contour(G_array,G_array,p2(:,:,1,3),[0 threshold],'Color','green','linestyle','--','LineWidth',1)
contour(G_array,G_array,p2(:,:,2,3),[0 threshold],'Color','green','linestyle',':','LineWidth',1)

% load(w5_filename);
% contour(G_array,G_array,p2(:,:,1,3),[0 threshold],'Color','magenta','linestyle','--','LineWidth',1)
% contour(G_array,G_array,p2(:,:,2,3),[0 threshold],'Color','magenta','linestyle',':','LineWidth',1)
% 
% load(w6_filename);
% contour(G_array,G_array,p2(:,:,1,3),[0 threshold],'Color','yellow','linestyle','--','LineWidth',1)
% contour(G_array,G_array,p2(:,:,2,3),[0 threshold],'Color','yellow','linestyle',':','LineWidth',1)

load(w1_filename);
contour(G_array,G_array,p2(:,:,3),[0 threshold],'Color','cyan','linestyle',':','LineWidth',1)
contour(G_array,G_array,p2(:,:,2),[0 threshold],'Color','cyan','linestyle','--','LineWidth',1)

% Plot outer bounds
f1 = @(G1,G2) G1+exp(-G1.*5)-1;
fimplicit(f1, [0 1.2 0 1.2], '-k','LineWidth',1)
f2 = @(G1,G2) G2+exp(-G2.*5)-1;
fimplicit(f2, [0 1.2 0 1.2], '-k','LineWidth',1)
f3 = @(G1,G2) G1+G2-2+exp(-(G1.*5+G2.*5)).*(2.+G1.*5+G2.*5);
fimplicit(f3, [0 1.2 0 1.2], '-k','LineWidth',1)

% Legends
h1 = plot(NaN, '--','Color','blue','LineWidth',1);
h2 = plot(NaN, ':','Color','blue','LineWidth',1);
h3 = plot(NaN, '--','Color','red','LineWidth',1);
h4 = plot(NaN, ':','Color','red','LineWidth',1);
h5 = plot(NaN, '--','Color','green','LineWidth',1);
h6 = plot(NaN, ':','Color','green','LineWidth',1);
% h7 = plot(NaN, '--','Color','magenta','LineWidth',1);
% h8 = plot(NaN, ':','Color','magenta','LineWidth',1);
% h9 = plot(NaN, '--','Color','yellow','LineWidth',1);
% h10 = plot(NaN, ':','Color','yellow','LineWidth',1);
h11 = plot(NaN, '--','Color','cyan','LineWidth',1);
h12 = plot(NaN, ':','Color','cyan','LineWidth',1);
% legend([h11 h12 h1 h2 h3 h4 h5 h6 h7 h8 h9 h10], ...
%     'w=1, policy 2', 'w=1, policy 1', ...
%     'w=2, policy 1', 'w=2, policy 2', ...
%     'w=3, policy 1', 'w=3, policy 2', ...
%     'w=4, policy 1', 'w=4, policy 2', ...
%     'w=5, policy 1', 'w=5, policy 2', ...
%     'w=6, policy 1', 'w=6, policy 2');
legend([h11 h12 h1 h2 h3 h4 h5 h6], ...
    'w=1, policy 1', 'w=1, policy 2', ...
    'w=2, policy 1', 'w=2, policy 2', ...
    'w=3, policy 1', 'w=3, policy 2', ...
    'w=4, policy 1', 'w=4, policy 2');

% Plot settings
xlabel('G_1')
ylabel('G_2')
axis([0 1.2 0 1.2])
grid on
savefig(class2_save_filename)