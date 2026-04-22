clc;
clear;
close all;

% pendulum parameters

m = 1.0;          
l = 1.0;          
g = 9.81;         
b = 0.15;         

dt = 0.02;
Tend = 8;
t = 0:dt:Tend;
N = length(t) - 1;

theta_ref = 0.0;     
theta0    = 0.35;      
thetad0   = 0.0;       
z0        = 0.0;       

e0 = theta0 - theta_ref;
x0 = [e0; thetad0; z0];


% linearized augmented model

A_c = [ 0              1                 0;
       -g/l      -b/(m*l^2)             0;
        1              0                 0 ];

B_c = [0;
       1/(m*l^2);
       0];

% simple forward Euler 
A = eye(3) + dt*A_c;
B = dt*B_c;


% weights

Q = diag([45 6 18]);   
R = 0.12;


% LQR gain- RL+LQR controller
[K_lqr,~,~] = dlqr(A,B,Q,R);

%% RL settings

rng(7);

its    = 220;
alpha0 = 0.06;
c0     = 0.10;

hist_rl    = zeros(its,1);
hist_rllqr = zeros(its,1);

%% RL 

K_rl = [0.15 0.05 0.02];

for k = 1:its
    
    ak = alpha0 / (1 + 0.02*k);
    ck = c0    / (1 + 0.01*k);
    
    Delta = sign(randn(size(K_rl)));
    
    Kp = K_rl + ck*Delta;
    Km = K_rl - ck*Delta;
    
    Jp = rolloutCostPendulum(A,B,Kp,Q,R,x0,N,theta_ref);
    Jm = rolloutCostPendulum(A,B,Km,Q,R,x0,N,theta_ref);
    
    ghat = ((Jp - Jm)/(2*ck)) .* (1./Delta);
    
    K_new = K_rl - ak*ghat;
    
    J_old = rolloutCostPendulum(A,B,K_rl,Q,R,x0,N,theta_ref);
    J_new = rolloutCostPendulum(A,B,K_new,Q,R,x0,N,theta_ref);
    
    if isfinite(J_new) && J_new <= J_old
        K_rl = K_new;
        hist_rl(k) = J_new;
    else
        hist_rl(k) = J_old;
    end
end

%% RL + LQR
% starts from LQR gain and refines

K_rllqr = K_lqr;

for k = 1:its
    
    ak = 0.025 / (1 + 0.02*k);
    ck = 0.025 / (1 + 0.01*k);
    
    Delta = sign(randn(size(K_rllqr)));
    
    Kp = K_rllqr + ck*Delta;
    Km = K_rllqr - ck*Delta;
    
    Jp = rolloutCostPendulum(A,B,Kp,Q,R,x0,N,theta_ref);
    Jm = rolloutCostPendulum(A,B,Km,Q,R,x0,N,theta_ref);
    
    ghat = ((Jp - Jm)/(2*ck)) .* (1./Delta);
    
    K_new = K_rllqr - ak*ghat;
    
    J_old = rolloutCostPendulum(A,B,K_rllqr,Q,R,x0,N,theta_ref);
    J_new = rolloutCostPendulum(A,B,K_new,Q,R,x0,N,theta_ref);
    
    if isfinite(J_new) && J_new <= J_old
        K_rllqr = K_new;
        hist_rllqr(k) = J_new;
    else
        hist_rllqr(k) = J_old;
    end
end

%% simulate final controllers

[theta_rl, thetad_rl, z_rl, tau_rl, J_rl] = runPendulum(A,B,K_rl,x0,N,theta_ref,Q,R);
[theta_rllqr, thetad_rllqr, z_rllqr, tau_rllqr, J_rllqr] = runPendulum(A,B,K_rllqr,x0,N,theta_ref,Q,R);

%% metrics
Ts_rl    = getSettlingTheta(t,theta_rl,theta_ref,0.02,thetad_rl,0.03);
Ts_rllqr = getSettlingTheta(t,theta_rllqr,theta_ref,0.02,thetad_rllqr,0.03);

Ue_rl    = sum(tau_rl.^2)*dt;
Ue_rllqr = sum(tau_rllqr.^2)*dt;

%% display
disp('Final gains')
disp(['RL baseline K = [', num2str(K_rl), ']'])
disp(['RL + LQR   K = [', num2str(K_rllqr), ']'])
disp(' ')

disp('Final rollout cost')
disp(['RL baseline : ', num2str(J_rl)])
disp(['RL + LQR    : ', num2str(J_rllqr)])
disp(' ')

disp('Settling time (s)')
disp(['RL baseline : ', num2str(Ts_rl)])
disp(['RL + LQR    : ', num2str(Ts_rllqr)])
disp(' ')

disp('Control energy')
disp(['RL baseline : ', num2str(Ue_rl)])
disp(['RL + LQR    : ', num2str(Ue_rllqr)])

%% final plots 

% 1) Pendulum Angle θ(t)
figure
plot(t,theta_rl,'--','LineWidth',2); hold on;
plot(t,theta_rllqr,'-','LineWidth',2);
yline(theta_ref,'--r','LineWidth',1.5);

grid on;
title('Output: Pendulum Angle \theta (t)');
xlabel('Time (s)');
ylabel('Angle (rad)');

legend('RL baseline','RL + LQR','Reference','Location','best');

% 2) Tracking Error z(t)
figure
plot(t,theta_rl - theta_ref,'--','LineWidth',2); hold on;
plot(t,theta_rllqr - theta_ref,'-','LineWidth',2);

grid on;
title('Tracking Error z(t)');
xlabel('Time (s)');
ylabel('Error');

legend('RL baseline','RL + LQR','Location','best');

% 3) Angular Velocity
figure
plot(t,thetad_rl,'--','LineWidth',2); hold on;
plot(t,thetad_rllqr,'-','LineWidth',2);

grid on;
title('Pendulum Angular Velocity');
xlabel('Time (s)');
ylabel('Angular Velocity (rad/s)');

legend('RL baseline','RL + LQR','Location','best');

% 4) Control Input
figure
plot(t(1:end-1),tau_rl,'--','LineWidth',2); hold on;
plot(t(1:end-1),tau_rllqr,'-','LineWidth',2);

grid on;
title('Control Input');
xlabel('Time (s)');
ylabel('Control');

legend('RL baseline','RL + LQR','Location','best');

% local functions

function J = rolloutCostPendulum(A,B,K,Q,R,x0,N,theta_ref)
    x = x0;
    J = 0;
    
    for i = 1:N
        tau = -K*x;
        
        if any(abs(x) > 1e3) || abs(tau) > 1e3
            J = 1e12;
            return
        end
        
        J = J + x'*Q*x + tau'*R*tau;
        x = A*x + B*tau;
        
        if any(~isfinite(x))
            J = 1e12;
            return
        end
    end
end

function [theta, thetad, z, tau_hist, J] = runPendulum(A,B,K,x0,N,theta_ref,Q,R)
    x = zeros(3,N+1);
    tau_hist = zeros(1,N);
    x(:,1) = x0;
    J = 0;
    
    for i = 1:N
        tau = -K*x(:,i);
        tau_hist(i) = tau;
        J = J + x(:,i)'*Q*x(:,i) + tau'*R*tau;
        x(:,i+1) = A*x(:,i) + B*tau;
    end
    
    theta = x(1,:) + theta_ref;
    thetad = x(2,:);
    z = x(3,:);
end

function Ts = getSettlingTheta(t,theta,theta_ref,tol_theta,thetad,tol_w)
    Ts = NaN;
    
    e = theta - theta_ref;
    
    for k = 1:length(t)
        c1 = all(abs(e(k:end)) <= tol_theta);
        c2 = all(abs(thetad(k:end)) <= tol_w);
        
        if c1 && c2
            Ts = t(k);
            return
        end
    end
end