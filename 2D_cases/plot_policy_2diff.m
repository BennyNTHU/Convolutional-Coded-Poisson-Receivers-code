clear; close all; clc;

% Filename
w1_filename = './2_diff_dist_data/2diff_w=1_L=40.mat';
w2_filename = './2_diff_dist_data/2diff_w=2_L=40.mat';
w3_filename = './2_diff_dist_data/2diff_w=3_L=40.mat';
w4_filename = './2_diff_dist_data/2diff_w=4_L=40.mat';
class1_save_filename = './stability_region/class1_2diff.fig';
class2_save_filename = './stability_region/class2_2diff.fig';

% num_of_class: decide the number of different class of traffic
num_of_class = 2;
num_of_receiver = 2;

% Compute the excess degree distributions of these two classes
% normalization to 1

delta = 0.001; % step size of G
% the range of G1 and G2
% the array of normalized poisson offered load
G_array = gpuArray(0:delta:1);

threshold = 10^-5; % if p<=threshold then we consider p=0
r11 = gpuArray([0.5 0.5].'); 
r21 = gpuArray([0.5 0].'); 

%plot the stability regions of class 1 users if p is 0 then the G=(G1,G2) is stable
figure(1)
hold on
% The boundary of stability region
load(w1_filename);
contour(G_array,G_array,p1(:,:,1,3),[0 threshold],'Color','magenta','linestyle',':','LineWidth',1)
contour(G_array,G_array,p1(:,:,2,3),[0 threshold],'Color','magenta','linestyle','--','LineWidth',1)

load(w2_filename);
contour(G_array,G_array,p1(:,:,1,3),[0 threshold],'Color','blue','linestyle','--','LineWidth',1)
contour(G_array,G_array,p1(:,:,2,3),[0 threshold],'Color','blue','linestyle',':','LineWidth',1)

load(w3_filename);
contour(G_array,G_array,p1(:,:,1,3),[0 threshold],'Color','red','linestyle','--','LineWidth',1)
contour(G_array,G_array,p1(:,:,2,3),[0 threshold],'Color','red','linestyle',':','LineWidth',1)

load(w4_filename);
contour(G_array,G_array,p1(:,:,1,3),[0 threshold],'Color','green','linestyle','--','LineWidth',1)
contour(G_array,G_array,p1(:,:,2,3),[0 threshold],'Color','green','linestyle',':','LineWidth',1)

f1 = @(G1,G2) G1+exp(-G1.*5)-1;
fimplicit(f1, [0 1.2 0 1.2], '-k','LineWidth',1)
f2 = @(G1,G2) G2+exp(-G2.*2.9796)-1;
fimplicit(f2, [0 1.2 0 1.2], '-k','LineWidth',1)
% f3 = @(G1,G2) G1+G2-2+2.*exp(-(G1.*5+G2.*2.9796))+(G1.*5+G2.*2.9796).*exp(-(G1.*5+G2.*2.9796));
% fimplicit(f3, [0 1.2 0 1.2], '-k','LineWidth',1)

% The third outer bound
alpha = (0:0.01:100);
G_sol = zeros(size(alpha));
f = @(G, a) G - 1 + exp(-((5+2.9796*a)/(1+a))*G);
G0 = 2; % Initial guess

for i = 1:numel(alpha)
    current_fun = @(G) f(G, alpha(i));
    G_sol(i) = fsolve(current_fun, G0); % Solve equation
end

G1 = G_sol.*(1./(1+alpha));
G2 = G_sol.*(alpha./(1+alpha));
plot(G1, G2, 'LineWidth', 1, 'Color','black');

% Legends
h1 = plot(NaN, '--','Color','blue','LineWidth',1);
h2 = plot(NaN, ':','Color','blue','LineWidth',1);
h3 = plot(NaN, '--','Color','red','LineWidth',1);
h4 = plot(NaN, ':','Color','red','LineWidth',1);
h5 = plot(NaN, '--','Color','green','LineWidth',1);
h6 = plot(NaN, ':','Color','green','LineWidth',1);
h11 = plot(NaN, '--','Color','magenta','LineWidth',1); 
h12 = plot(NaN, ':','Color','magenta','LineWidth',1); 
legend([h11 h12 h1 h2 h3 h4 h5 h6], ...
    'w=1, policy 1', 'w=1, policy 2', ...
    'w=2, policy 1', 'w=2, policy 2', ...
    'w=3, policy 1', 'w=3, policy 2', ...
    'w=4, policy 1', 'w=4, policy 2', ...
    'Location', 'east'); % Change the location to east

% Plot settings
xlabel('G_1')
ylabel('G_2')
axis([0 1.2 0 1.2])
grid on
savefig(class1_save_filename)

% plot the stability regions of class 2 users if p is 0 then the G=(G1,G2) is stable
figure(2)
hold on
% The boundary of stability region
load(w1_filename);
contour(G_array,G_array,p1(:,:,1,3),[0 threshold],'Color','magenta','linestyle',':','LineWidth',1)
contour(G_array,G_array,p1(:,:,2,3),[0 threshold],'Color','magenta','linestyle','--','LineWidth',1)

load(w2_filename);
contour(G_array,G_array,p2(:,:,1,3),[0 threshold],'Color','blue','linestyle','--','LineWidth',1)
contour(G_array,G_array,p2(:,:,2,3),[0 threshold],'Color','blue','linestyle',':','LineWidth',1)

load(w3_filename);
contour(G_array,G_array,p2(:,:,1,3),[0 threshold],'Color','red','linestyle','--','LineWidth',1)
contour(G_array,G_array,p2(:,:,2,3),[0 threshold],'Color','red','linestyle',':','LineWidth',1)

load(w4_filename);
contour(G_array,G_array,p2(:,:,1,3),[0 threshold],'Color','green','linestyle','--','LineWidth',1)
contour(G_array,G_array,p2(:,:,2,3),[0 threshold],'Color','green','linestyle',':','LineWidth',1)

f1 = @(G1,G2) G1+exp(-G1.*5)-1;
fimplicit(f1, [0 1.2 0 1.2], '-k','LineWidth',1)
f2 = @(G1,G2) G2+exp(-G2.*2.9796)-1;
fimplicit(f2, [0 1.2 0 1.2], '-k','LineWidth',1)
% f3 = @(G1,G2) G1+G2-2+2.*exp(-(G1.*5+G2.*2.9796))+(G1.*5+G2.*2.9796).*exp(-(G1.*5+G2.*2.9796));
% fimplicit(f3, [0 1.2 0 1.2], '-k','LineWidth',1)

% The third outer bound
alpha = (0:0.01:100);
G_sol = zeros(size(alpha));
f = @(G, a) G - 1 + exp(-((5+2.9796*a)/(1+a))*G);
G0 = 2; % Initial guess

for i = 1:numel(alpha)
    current_fun = @(G) f(G, alpha(i));
    G_sol(i) = fsolve(current_fun, G0); % Solve equation
end

G1 = G_sol.*(1./(1+alpha));
G2 = G_sol.*(alpha./(1+alpha));
plot(G1, G2, 'LineWidth', 1, 'Color','black');

% Legends
h1 = plot(NaN, '--','Color','blue','LineWidth',1);
h2 = plot(NaN, ':','Color','blue','LineWidth',1);
h3 = plot(NaN, '--','Color','red','LineWidth',1);
h4 = plot(NaN, ':','Color','red','LineWidth',1);
h5 = plot(NaN, '--','Color','green','LineWidth',1);
h6 = plot(NaN, ':','Color','green','LineWidth',1);
h11 = plot(NaN, '--','Color','magenta','LineWidth',1);
h12 = plot(NaN, ':','Color','magenta','LineWidth',1); 
legend([h11 h12 h1 h2 h3 h4 h5 h6], ...
    'w=1, policy 1', 'w=1, policy 2', ...
    'w=2, policy 1', 'w=2, policy 2', ...
    'w=3, policy 1', 'w=3, policy 2', ...
    'w=4, policy 1', 'w=4, policy 2', ...
    'Location', 'east'); % Change the location to east

% Plot settings
xlabel('G_1')
ylabel('G_2')
axis([0 1.2 0 1.2])
grid on
savefig(class2_save_filename)
