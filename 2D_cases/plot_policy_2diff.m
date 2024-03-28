clear; close all; clc;

is_regular = true; % Choose degree distribution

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
contour(G_array,G_array,p1(:,:,1,3),[0 threshold],'Color','magenta','linestyle','--','LineWidth',1)
contour(G_array,G_array,p1(:,:,2,3),[0 threshold],'Color','magenta','linestyle',':','LineWidth',1)

load(w2_filename);
contour(G_array,G_array,p1(:,:,1,3),[0 threshold],'Color','blue','linestyle','--','LineWidth',1)
contour(G_array,G_array,p1(:,:,2,3),[0 threshold],'Color','blue','linestyle',':','LineWidth',1)

load(w3_filename);
contour(G_array,G_array,p1(:,:,1,3),[0 threshold],'Color','red','linestyle','--','LineWidth',1)
contour(G_array,G_array,p1(:,:,2,3),[0 threshold],'Color','red','linestyle',':','LineWidth',1)

load(w4_filename);
contour(G_array,G_array,p1(:,:,1,3),[0 threshold],'Color','#77AC30','linestyle','--','LineWidth',1) % green
contour(G_array,G_array,p1(:,:,2,3),[0 threshold],'Color','#77AC30','linestyle',':','LineWidth',1) % green

if (is_regular == true)
    % outer bound of policy 1
    f1 = @(G1,G2) G1+G2+exp(-G1.*5-G2*5)-1;
    fimplicit(f1, [0 1 0 1], '--k','LineWidth',1)

    % outer bound of policy 2
    f2 = @(G1,G2) G1+G2+0.5*(exp(-G1.*5) + exp(-G1.*5-2*G2*5))-1;
    fimplicit(f2, [0 1 0 1], '-k','LineWidth',1)

    f3 = @(G1,G2) G2-0.5+0.5*exp(-2*G2*5);
    fimplicit(f3, [0 1 0 1], '-.k','LineWidth',1)
else
    % outer bound of policy 1
    f1 = @(G1,G2) G1+G2+exp(-G1.*5-G2*2.9796)-1;
    fimplicit(f1, [0 1 0 1], '--k','LineWidth',1)

    % outer bound of policy 2
    f2 = @(G1,G2) G1+G2+0.5*(exp(-G1.*5) + exp(-G1.*5-2*G2*2.9796))-1;
    fimplicit(f2, [0 1 0 1], '-k','LineWidth',1)

    f3 = @(G1,G2) G2-0.5+0.5*exp(-2*G2*2.9796);
    fimplicit(f3, [0 1 0 1], '-.k','LineWidth',1)
end

% Legends
h1 = plot(NaN, '--','Color','magenta','LineWidth',1);
h2 = plot(NaN, ':','Color','magenta','LineWidth',1);
h3 = plot(NaN, '--','Color','blue','LineWidth',1);
h4 = plot(NaN, ':','Color','blue','LineWidth',1);
h5 = plot(NaN, '--','Color','red','LineWidth',1);
h6 = plot(NaN, ':','Color','red','LineWidth',1);
h7 = plot(NaN, '--','Color','#77AC30','LineWidth',1); % green
h8 = plot(NaN, ':','Color','#77AC30','LineWidth',1); % green
legend([h1 h2 h3 h4 h5 h6 h7 h8], ...
    'w=1, policy 1', 'w=1, policy 2', ...
    'w=2, policy 1', 'w=2, policy 2', ...
    'w=3, policy 1', 'w=3, policy 2', ...
    'w=4, policy 1', 'w=4, policy 2', ...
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
contour(G_array,G_array,p2(:,:,1,3),[0 threshold],'Color','magenta','linestyle','--','LineWidth',1)
contour(G_array,G_array,p2(:,:,2,3),[0 threshold],'Color','magenta','linestyle',':','LineWidth',1)

load(w2_filename);
contour(G_array,G_array,p2(:,:,1,3),[0 threshold],'Color','blue','linestyle','--','LineWidth',1)
contour(G_array,G_array,p2(:,:,2,3),[0 threshold],'Color','blue','linestyle',':','LineWidth',1)

load(w3_filename);
contour(G_array,G_array,p2(:,:,1,3),[0 threshold],'Color','red','linestyle','--','LineWidth',1)
contour(G_array,G_array,p2(:,:,2,3),[0 threshold],'Color','red','linestyle',':','LineWidth',1)

load(w4_filename);
contour(G_array,G_array,p2(:,:,1,3),[0 threshold],'Color','#77AC30','linestyle','--','LineWidth',1) % green
contour(G_array,G_array,p2(:,:,2,3),[0 threshold],'Color','#77AC30','linestyle',':','LineWidth',1) % green

if (is_regular == true)
    % outer bound of policy 1
    f1 = @(G1,G2) G1+G2+exp(-G1.*5-G2*5)-1;
    fimplicit(f1, [0 1 0 1], '--k','LineWidth',1)

    % outer bound of policy 2
    f2 = @(G1,G2) G1+G2+0.5*(exp(-G1.*5) + exp(-G1.*5-2*G2*5))-1;
    fimplicit(f2, [0 1 0 1], '-k','LineWidth',1)

    f3 = @(G1,G2) G2-0.5+0.5*exp(-2*G2*5);
    fimplicit(f3, [0 1 0 1], '-.k','LineWidth',1)
else
    % outer bound of policy 1
    f1 = @(G1,G2) G1+G2+exp(-G1.*5-G2*2.9796)-1;
    fimplicit(f1, [0 1 0 1], '--k','LineWidth',1)

    % outer bound of policy 2
    f2 = @(G1,G2) G1+G2+0.5*(exp(-G1.*5) + exp(-G1.*5-2*G2*2.9796))-1;
    fimplicit(f2, [0 1 0 1], '-k','LineWidth',1)

    f3 = @(G1,G2) G2-0.5+0.5*exp(-2*G2*2.9796);
    fimplicit(f3, [0 1 0 1], '-.k','LineWidth',1)
end

% Legends
h1 = plot(NaN, '--','Color','magenta','LineWidth',1);
h2 = plot(NaN, ':','Color','magenta','LineWidth',1);
h3 = plot(NaN, '--','Color','blue','LineWidth',1);
h4 = plot(NaN, ':','Color','blue','LineWidth',1);
h5 = plot(NaN, '--','Color','red','LineWidth',1);
h6 = plot(NaN, ':','Color','red','LineWidth',1);
h7 = plot(NaN, '--','Color','#77AC30','LineWidth',1); 
h8 = plot(NaN, ':','Color','#77AC30','LineWidth',1); 
legend([h1 h2 h3 h4 h5 h6 h7 h8], ...
    'w=1, policy 1', 'w=1, policy 2', ...
    'w=2, policy 1', 'w=2, policy 2', ...
    'w=3, policy 1', 'w=3, policy 2', ...
    'w=4, policy 1', 'w=4, policy 2', ...
    'Location', 'northeast'); % Change the location

% Plot settings
xlabel('G_1')
ylabel('G_2')
axis([0 1 0 1])
grid on
savefig(class2_save_filename)
