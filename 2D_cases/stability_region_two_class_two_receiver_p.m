clc; clear; close all;
tic

%%%%%%%%%%%%%%%%%%%%% Parameters you may tune %%%%%%%%%%%%%%%%%%
w=5; % smooth window size
is_regular = false; % Choose degree distribution
L=40; % number of stages. Please choose L to be the multiple of 4 since we need L/4-th stage for convergence test
itetime=100000; % number of iteration
maxG = 1; % Theoretically possible upper bound. For example, for D-fold ALOHA, it is D
delta = 0.01; % step size of G
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% filenames
if (is_regular == true)
    dist_type = 'regular';
    data_dir = './regular_data/';
    threeDdir = './regular_3D/';
    plot_dir = './regular_plot/';
else
    dist_type = '2diff';
    data_dir = './2_diff_dist_data/';
    threeDdir = './2_diff_dist_3D/';
    plot_dir = './2_diff_dist_plot/';
end
mat_file_name = [data_dir dist_type '_w=' num2str(w) '_L=' num2str(L) '.mat'];
fig_file_name = [dist_type '_w=' num2str(w) '_L=' num2str(L) '.fig'];

% Avoid tuning parameters below 
% num_of_class: decide the number of different class of traffic
num_of_class = 2;
num_of_receiver = 2;

% the array of normalized poisson offered load
G_array = gpuArray(0:delta:maxG);

%routing policy: Note that r11+r12=1 and r21+r22=1.
r11 = gpuArray([0.5 0.5].'); 
r21 = gpuArray([0.5 0].'); 

% Partition matrix. The dimension should be same as r11 and r21
F1 = gpuArray([0.5 0.5].'); 

% if p<=threshold then we consider p=0
threshold = 10^-5; 

% degree distributions
if (is_regular == true)
    %class 1 degree distribution x^5 
    deg_dist = gpuArray([0 0 0 0 0 1 0; 0 0 0 0 0 1 0;]);
else
    %class 2 degree distribution 0.5102x^2+0.4898x^4
    deg_dist = gpuArray([0 0 0 0 0 1 0; 0 0 0.5102 0 0.4898 0 0]);
end

% Compute the excess degree distributions of these two classes
deg_dist = gpuArray(deg_dist./sum(deg_dist,2)); % normalization to 1
exc_deg_dist = ((0:length(deg_dist)-1).*deg_dist); % differentiation
mean_degree = gpuArray(sum(exc_deg_dist,2));
exc_deg_dist = exc_deg_dist(:,2:end);
exc_deg_dist = exc_deg_dist./sum(exc_deg_dist,2);
md1 = mean_degree(1);
md2 = mean_degree(2);

% Initial conditions
% p: the receiver end of a randomly selected edge has not been successfully received
% p1^{(0)}=p2^{(0)}=1. The first two dimensions represents for (G1, G2),
% the third dimension is 4 edge types. The fourth is the dimension for
% stage. However, it is i,possible to store all the stage due to memory
% issue. Hence I only store the stage 1, L/4, and L/2
p1 = gpuArray(ones(length(G_array),length(G_array),length(r11),3)); % p_{k,1}
p2 = gpuArray(ones(length(G_array),length(G_array),length(r11),3)); % p_{k,2}

% Iterations
% carry out itetime number of iterations. Note that there are L stages here
% The class, stages and G are all independent. However, due to memory
% issue, we have to break one dimension into loops

parfor G2 = 1:1+maxG/delta
    g2 = (G2-1)*delta;
    
    % Initialization
    % For fixed G2, consider the value of p_k^i of each G1
    temp_p1 = gpuArray(ones(length(G_array),length(r11),L)); % p_{k,1}, The last w-1 stages are punctured; no need to track.
    temp_p2 = gpuArray(ones(length(G_array),length(r11),L)); % p_{k,2}, The last w-1 stages are punctured; no need to track.

    % q1 & q2
    q1 = gpuArray(lambda(temp_p1,1,exc_deg_dist)); % q1
    q2 = gpuArray(lambda(temp_p2,2,exc_deg_dist)); % q2

    for i_7 = 1 : itetime % loop for iteration
        % The sum for \hat\ell
        sum1 = gpuArray(zeros(size(temp_p1))); 
        sum2 = gpuArray(zeros(size(temp_p2)));

        % \tilde\rho_{j,\hat\ell}^{(i)}
        rho1 = gpuArray(zeros(length(G_array),length(r11),L)); % The last w-1 stages are punctured; no need to track. 
        rho2 = gpuArray(zeros(length(G_array),length(r11),L)); 
    
        % Compute the offered load \tilde\rho_{j,\hat\ell}^{(i)} first
        for ell=1:L % loop for \ell in the equation
            for hat_ell=max(1,ell-w+1):ell % loop for \hat\ell
                if (hat_ell > L-w+1)
                    %the reduced rho of receiver 1 is 0 due to puncturing
                    rho_11 = gpuArray(((r11./F1).*repmat(G_array,length(r11),1)).'.*0);
                    rho_21 = gpuArray(((r21./F1).*repmat(g2, length(r11),length(G_array))).'.*0);
                    %the reduced rho of receiver 2 is 0 due to puncturing
                    rho_12 = gpuArray((((1-r11)./(1-F1)).*repmat(G_array,length(r11),1)).'.*0);
		            rho_22 = gpuArray((((1-r21)./(1-F1)).*repmat(g2, length(r11),length(G_array))).'.*0);
                else
		            %the reduced rho of receiver 1
                    rho_11 = gpuArray(((r11./F1).*repmat(G_array,length(r11),1)).'.*q1(:,:,hat_ell).*md1./w);
                    rho_21 = gpuArray(((r21./F1).*repmat(g2, length(r11),length(G_array))).'.*q2(:,:,hat_ell).*md2./w);
                    %the reduced rho of receiver 2
                    rho_12 = gpuArray((((1-r11)./(1-F1)).*repmat(G_array,length(r11),1)).'.*q1(:,:,hat_ell).*md1./w);
		            rho_22 = gpuArray((((1-r21)./(1-F1)).*repmat(g2, length(r11),length(G_array))).'.*q2(:,:,hat_ell).*md2./w);
                end
                rho1(:,:,ell) = rho1(:,:,ell) + rho_11 + rho_21;
                rho2(:,:,ell) = rho2(:,:,ell) + rho_12 + rho_22;
            end
        end
        
        Psuc1 = gpuArray(exp(-rho1));
        Psuc2 = gpuArray(exp(-rho2));

        % r_{k,j}*P_{suc,k,j} in the summation of \ell
        r1_P_suc1 = gpuArray(r11.'.*Psuc1 + (1-r11).'.*Psuc2);
        r2_P_suc2 = gpuArray(r21.'.*Psuc1 + (1-r21).'.*Psuc2);

        for l=1:L % loop for \ell in the equation
            for s=l:min(l+w-1,L) % loop for \hat\ell
                % the success prob of receiver end of a randomly selected edge
                % update the summation of \hat\ell
                sum1(:,:,l) = sum1(:,:,l) + r1_P_suc1(:,:,s);
                sum2(:,:,l) = sum2(:,:,l) + r2_P_suc2(:,:,s);
            end
        end

        % judge for convergence
        diff1 = gpuArray(abs(1-(1/w).*sum1-temp_p1));
        diff2 = gpuArray(abs(1-(1/w).*sum2-temp_p2));
        if (all(diff1(:)<10^-8) && all(diff2(:)<10^-8))
            break
        end
        
        %Update p1 and p2
        temp_p1 =  gpuArray(1 - (1/w).*(sum1));   
        temp_p2 =  gpuArray(1 - (1/w).*(sum2));

        % Update q1 and q2
        q1 = gpuArray(lambda(temp_p1,1,exc_deg_dist)); % q1
        q2 = gpuArray(lambda(temp_p2,2,exc_deg_dist)); % q2
    end

    p1(G2,:,:,:) = temp_p1(:,:,[1,L/4,L/2]);
    p2(G2,:,:,:) = temp_p2(:,:,[1,L/4,L/2]);
end
toc

% save data
save(mat_file_name)

% load data
load(mat_file_name)

% plot the stability regions of class 1 users if p is 0 then the G=(G1,G2) is stable
figure(1)
hold on
% If converges finely, all the copies should have same percolation
% boundary. Hence we may just see the middle. Don't be frightened by the
% numbers, they're just color codes
contour(G_array,G_array,p1(:,:,1,3),[0 threshold],'Color',[0, 0.4470, 0.7410],'linestyle','--','LineWidth',2)
h1 = plot(NaN, ':','Color',[0, 0.4470, 0.7410],'LineWidth',2);
contour(G_array,G_array,p1(:,:,2,3),[0 threshold],'Color',[0.6350, 0.0780, 0.1840],'linestyle','-','LineWidth',2)
h2 = plot(NaN, '--','Color',[0.6350, 0.0780, 0.1840],'LineWidth',2);
%contour(G_array,G_array,p1(:,:,3,3),[0 threshold],'Color',[0.9290, 0.6940, 0.1250],'linestyle',':','LineWidth',2)
%h3 = plot(NaN, '-','Color',[0.9290, 0.6940, 0.1250],'LineWidth',2);
%contour(G_array,G_array,p1(:,:,4,3),[0 threshold],'Color',[0.4660, 0.6740, 0.1880],'linestyle','-.','LineWidth',2)
%h4 = plot(NaN, '-.','Color',[0.4660, 0.6740, 0.1880],'LineWidth',2);
legend([h1 h2],'r_{11} = 0.5, r_{12} = 0.5, r_{21} = 0.5, r_{22} = 0.5','r_{11} = 0.5, r_{12} = 0.5, r_{21} = 0, r_{22} = 1')
%legend([h1 h2 h3 h4],'r_{11} = 0.5, r_{12} = 0.5, r_{21} = 0.5, r_{22} = 0.5','r_{11} = 0.5, r_{12} = 0.5, r_{21} = 0, r_{22} = 1','r_{11} = 0.9, r_{12} = 0.1, r_{21} = 0, r_{22} = 1','r_{11} = 0.3, r_{12} = 0.7, r_{21} = 0.7, r_{22} = 0.3')
xlabel('G_1')
ylabel('G_2')
axis([0 maxG 0 maxG])
grid on
savefig([plot_dir 'class1_' fig_file_name])

%plot the stability regions of class 2 users if p is 0 then the G=(G1,G2) is stable
figure(2)
hold on
contour(G_array,G_array,p2(:,:,1,3),[0 threshold],'Color',[0, 0.4470, 0.7410],'linestyle','--','LineWidth',2)
h1 = plot(NaN, ':','Color',[0, 0.4470, 0.7410],'LineWidth',2);
contour(G_array,G_array,p2(:,:,2,3),[0 threshold],'Color',[0.6350, 0.0780, 0.1840],'linestyle','-','LineWidth',2)
h2 = plot(NaN, '--','Color',[0.6350, 0.0780, 0.1840],'LineWidth',2);
legend([h1 h2],['r_{11} = ' sprintf('%4.1f', r11(1))  ', r_{21} = ' sprintf('%4.1f', r21(1))],['r_{11} = ' sprintf('%4.1f', r11(2)) ', r_{21} = ' sprintf('%4.1f', r21(2))], 'AutoUpdate','off')
xlabel('G_1')
ylabel('G_2')
axis([0 maxG 0 maxG])
grid on
savefig([plot_dir 'class2_' fig_file_name])

% plot 3D surface of p1 of policy 1
figure(3)
h = surf(G_array,G_array,p1(:,:,1,3));
set(h,'edgecolor','none')
colorbar
xlabel('G_1')
ylabel('G_2')
zlabel('p_1')
grid on
savefig([threeDdir 'policy1_class1_' fig_file_name])

% plot 3D surface of p2 of policy 1
figure(4)
h = surf(G_array,G_array,p2(:,:,1,3));
set(h,'edgecolor','none')
colorbar
xlabel('G_1')
ylabel('G_2')
zlabel('p_2')
grid on
savefig([threeDdir 'policy1_class2_' fig_file_name])

% plot 3D surface of p1 of policy 2
figure(5)
h = surf(G_array,G_array,p1(:,:,2,3));
set(h,'edgecolor','none')
colorbar
xlabel('G_1')
ylabel('G_2')
zlabel('p_1')
grid on
savefig([threeDdir 'policy2_class1_' fig_file_name])

% plot 3D surface of p2 of policy 2
figure(6)
h = surf(G_array,G_array,p2(:,:,2,3));
set(h,'edgecolor','none')
colorbar
xlabel('G_1')
ylabel('G_2')
zlabel('p_2')
grid on
savefig([threeDdir 'policy2_class2_' fig_file_name])

function lam = lambda(x,class,exc_deg_dist)
    power_list = gpuArray(reshape(0:length(exc_deg_dist)-1,[1,1,1,length(exc_deg_dist)]));
    reshaped_exc = gpuArray(reshape(exc_deg_dist(class,:),[1,1,1,length(exc_deg_dist)]));
    % sum over the foruth dimension
    lam = sum((repmat(x,[1,1,1,length(exc_deg_dist)]).^power_list).*reshaped_exc,4);
end
