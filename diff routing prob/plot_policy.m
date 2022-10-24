close all;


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
hold on
%load data
load('./regular_data/regular_w=2_L=40.mat');
% If converges finely, all the copies should have same percolation
% boundary. Hence we may just see the middle. Don't be frightened by the
% numbers, they're just color codes
contour(G_array,G_array,p1(:,:,1,3),[0 threshold],'Color',[0, 0.4470, 0.7410],'linestyle','--','LineWidth',2)
h1 = plot(NaN, ':','Color',[0, 0.4470, 0.7410],'LineWidth',2);
contour(G_array,G_array,p1(:,:,2,3),[0 threshold],'Color',[0.6350, 0.0780, 0.1840],'linestyle','-','LineWidth',2)
h2 = plot(NaN, ':','Color',[0.6350, 0.0780, 0.1840],'LineWidth',2);
legend([h1 h2],'r_{11} = 0.5, r_{12} = 0.5, r_{21} = 0.5, r_{22} = 0.5','r_{11} = 0.5, r_{12} = 0.5, r_{21} = 0, r_{22} = 1')

hold on
load('./regular_data/regular_w=3_L=40.mat');
h3 = plot(NaN, '--','Color',[0, 0.4470, 0.7410],'LineWidth',2);
contour(G_array,G_array,p1(:,:,2,3),[0 threshold],'Color',[0.6350, 0.0780, 0.1840],'linestyle','-','LineWidth',2)
h4 = plot(NaN, '--','Color',[0.6350, 0.0780, 0.1840],'LineWidth',2);
legend([h3 h4],'r_{11} = 0.5, r_{12} = 0.5, r_{21} = 0.5, r_{22} = 0.5','r_{11} = 0.5, r_{12} = 0.5, r_{21} = 0, r_{22} = 1')

hold on
load('./regular_data/regular_w=4_L=40.mat');
h5 = plot(NaN, '-','Color',[0, 0.4470, 0.7410],'LineWidth',2);
contour(G_array,G_array,p1(:,:,2,3),[0 threshold],'Color',[0.6350, 0.0780, 0.1840],'linestyle','-','LineWidth',2)
h6 = plot(NaN, '-','Color',[0.6350, 0.0780, 0.1840],'LineWidth',2);
legend([h5 h6],'r_{11} = 0.5, r_{12} = 0.5, r_{21} = 0.5, r_{22} = 0.5','r_{11} = 0.5, r_{12} = 0.5, r_{21} = 0, r_{22} = 1')

xlabel('G_1')
ylabel('G_2')
axis([0 1 0 1])
grid on
savefig('class1_regular.fig')

%plot the stability regions of class 2 users if p is 0 then the G=(G1,G2)
%is stable
figure(2)
hold on
contour(G_array,G_array,p2(:,:,1,3),[0 threshold],'Color',[0, 0.4470, 0.7410],'linestyle','--','LineWidth',2)
h1 = plot(NaN, ':','Color',[0, 0.4470, 0.7410],'LineWidth',2);
contour(G_array,G_array,p2(:,:,2,3),[0 threshold],'Color',[0.6350, 0.0780, 0.1840],'linestyle','-','LineWidth',2)
h2 = plot(NaN, '--','Color',[0.6350, 0.0780, 0.1840],'LineWidth',2);
legend([h1 h2],['r_{11} = ' sprintf('%4.1f', r11(1))  ', r_{21} = ' sprintf('%4.1f', r21(1))],['r_{11} = ' sprintf('%4.1f', r11(2)) ', r_{21} = ' sprintf('%4.1f', r21(2))], 'AutoUpdate','off')
xlabel('G_1')
ylabel('G_2')
axis([0 1 0 1])
grid on
savefig('class2_regular.fig')