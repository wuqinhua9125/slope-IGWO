function cases = ch5_cases()
% Define the benchmark slope cases for Chapter 5.
% Coordinate convention: toe at (0,0), slope face rising to the right.
%   H    : slope height (m)
%   beta : slope angle (deg)
%   gam  : unit weight (kN/m^3)
%   c    : effective cohesion (kPa)
%   phi  : effective friction angle (deg)
%   name : case label
%   src  : literature source
%   ref  : literature reference factor of safety
%
% Cases 1-4 are homogeneous slopes taken directly from Cheng et al. (2007),
% "Two-dimensional slope stability analysis by limit equilibrium and
% strength reduction methods", Computers and Geotechnics 34(3):137-150,
% Table 1 (H=6 m, beta=45 deg, gamma=20 kN/m^3). The 'ref' value is the
% Morgenstern-Price (f(x)=1.0, equivalent to Spencer) factor of safety
% reported in that table; the present study recomputes the factor of safety
% with the simplified Bishop method and compares against this reference.
    cases(1) = struct('name','Case 1','src','Cheng et al. (2007)', ...
        'H',6.0,'beta',45.0,'gam',20.0,'c',2.0,'phi',25.0,'ref',0.74);
    cases(2) = struct('name','Case 2','src','Cheng et al. (2007)', ...
        'H',6.0,'beta',45.0,'gam',20.0,'c',5.0,'phi',25.0,'ref',0.98);
    cases(3) = struct('name','Case 3','src','Cheng et al. (2007)', ...
        'H',6.0,'beta',45.0,'gam',20.0,'c',5.0,'phi',35.0,'ref',1.28);
    cases(4) = struct('name','Case 4','src','Cheng et al. (2007)', ...
        'H',6.0,'beta',45.0,'gam',20.0,'c',10.0,'phi',35.0,'ref',1.63);
    % Case 5: domestic highway cut slope (secondary validation)
    cases(5) = struct('name','Case 5','src','Highway cut slope (this study)', ...
        'H',14.0,'beta',38.66,'gam',19.0,'c',17.0,'phi',22.0,'ref',0.0);
end
