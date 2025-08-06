#include <iostream>
#include <fstream>
#include <string>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <ctime>
#include <iomanip>
#include <sstream>
#include <math.h>
#include <algorithm>
#include <chrono>
#include <vector>

using namespace std;

/* User input parameters */
double h_loc = 0.0;

// 1. Sampling criteria
int const N_SEED = 500, N_SAMPLE1 = 2000, N_SAMPLE2 = 4000; /*N_SEED is the number of seeds(tables) which generates a random sequence for single spin flip. N_SAMPLE1/2 is the number steps during stabilization/sampling process*/
int const N_SUS_STABLE = 20, N_SUS_SAMPLE = 200, N_SUS_STATES = 300;
double T_init = 10000.0;
double T_step = 1.01;
double T_end = 1e-3;

std::vector<int> loaded_i;
std::vector<int> loaded_j;
std::vector<int> loaded_k;

int repeat_WLA = 1;
int stablize_SSF = 10;

// 2. AC Magnetic field
double b0 = 0.01;
double b1 = 0.0;
double b2 = 0.0;
double ac_freq = 0.05;
int const N_SAMPLE3 = 800, N_SHUFFLE = 25;

// 3. Cell dimension
bool pure_DIO = true;

int const I = 4, J = 4, K = 12; /*This is the size of unit cells. Heterostructure is along z direction. Grid number of i,j,k is four time of I and J and K. I,J,K are number of unite cells.*/
int const Ir_end = 12, Ti_end = 19; /*They tell you where the Ti layer and Ir layer ends. For example, Ir_end = 20, Ti_end=28 means that for k from 0 to 19 B site is Ir. for k from 20 to 27, K site is Ti. for k from 28 to all the way top, B site is Ir again.*/

// Input Parameters
int AIAO_top = 1, AIAO_bot = -1; /*AIAO =1 means one AIAO domain for top or bottome layer. AIAO=-1 means another domain, or you can call it AOAI. Here, AIAO=0 means you change the material to Dy2Ti2O7.*/
double J_ex = 1.41;/*This is NN model. J_ex is positive. h_loc is the h_loc strength provided by each Ir atom. Within the bulk of R2Ir2O7, each R atom has 6 Ir neighbors*/
double H_loc[4 * K]; /*This is the array telling the H_loc stregth. It is different layer by layer for a heterostructure*/
int site[4 * I][4 * J][4 * K], type[4 * I][4 * J][4 * K], s_cur[4 * I][4 * J][4 * K], s_init[4 * I][4 * J][4 * K]; /*site is the atom info. site=0 for empty, site=1 for rare earth, site=2 for Ti or Ir. type tells four different types of rare earth. s stores all spin config. s=1 means AIAO. s=-1 means AOAI*/
int s_trans[4 * I][4 * J][4 * K];

// Static constants
double const total_spin = I * J * K * 16.0;
double const pi = 4.0 * atan(1.0);
double const geometric = 1.0 / sqrt(3.0);

// Worm/Loop-algorithm
double threshold = total_spin; /*dE > threshold, Abort*/
int tetrahedra[4 * I][4 * J][4 * K][2];
int tetra[4 * I][4 * J][4 * K][2]; /*This is a label for loop algorithm, whether we have visited a specific tetrahedra. Non-visited=0;visited once=1;visited twice=2*/
int loop_i[8 * I * J * K], loop_j[8 * I * J * K], loop_k[8 * I * J * K]; /*This is a chain recording the spin that we flipped in the loop algorithm*/
int loop_tetra_i[8 * I * J * K], loop_tetra_j[8 * I * J * K], loop_tetra_k[8 * I * J * K], loop_tetra_type[8 * I * J * K];
double loop_dE[8 * I * J * K]; /*This is a chain recording energy change that flipped in the loop algorithm*/
int loop_seed_i[I * J * K * 4 * 2][N_SEED], loop_seed_j[I * J * K * 4 * 2][N_SEED], loop_seed_k[I * J * K * 4 * 2][N_SEED];
int loop_seed_d[I * J * K * 4 * 2][N_SEED];
int smallLoop_begin; /*This is the number (loop_step), at which the small loop starts*/
int loop_case;
int loop_step;
double cur_energy;
int case0, case1, case2, case3;

// Function - Initialization
void init_lattice();
void init_h_loc();
void init_h_loc_2();
void init_spin();
void init_seed();

// Function - General
double local_EJ(int sp, int i, int j, int k);
double local_EH_loc(int sp, int i, int j, int k);
double local_EH(int sp, int i, int j, int k);
double local_dE(int sp, int i, int j, int k);
double E_init();
void M_init();
double conductivity_evolve(int* ijk, double* dE);
double conductivity_evolve_ground(int* ijk, double* dE);

// Function - Monte Carlo related
void copy_spin();
void copy_spin_2();
void mono();
void mono_snapshot();
void sample(int* ijk, double* dE, double* result);

// Function - Worm/Loop algorithm
void clear_tetra(int step_end);
void clear_spinflip(int step_begin, int step_end);
void sigmadE_smallLoop(int step_end, double sigmadE);
void init_loop_seed();
void tetra_coordinate(int* i, int* j, int* k, int spin_num, int tetratype);
void tetra_rearrange(int* i, int* j, int* k, int tetratype);
void tetra_info_update(int* i, int* j, int* k, int loop_step, int tetratype);
void spin_info_update(int* i, int* j, int* k, int flip_num, int loop_step);

// Function - Helper function
double min3(double a, double b, double c);
double min4(double a, double b, double c, double d);
double myrand(unsigned int& iseed);
inline int random_int_myrand(double rand, int high);

unsigned int seed = (unsigned int)time(NULL);

// Function - Print
void init_info();
void print_lattice();
void print_s();
void print_sII();

/*More information on type and spin direction.
 type = 0 for (0,0,0), type = 1 for (0,1/4,1/4) type = 2 for (1/4,0,1/4) type = 3 for (1/4,1/4,0) for site Dy
 type = 0 for (1/2,0,0), type = 1 for (1/2,1/4,1/4) type = 2 for (1/4,1/2,1/4) type = 3 for (1/4,1/4,1/2) for site Ti
 This is an Ising model with s=+-1
 for s=1, s~(-1,-1,-1) for type 0, s~(-1,1,1) for type 1, s~(1,-1,1) for type 2, s~(1,1,-1) for type 3*/
int seed_i[I * J * K * 16][N_SEED], seed_j[I * J * K * 16][N_SEED], seed_k[I * J * K * 16][N_SEED]; /*random sequence to do single spin flip*/
double T = 0; /*T is the temperature. The unit of J and T is K, and the unit of b is tesla*/
//check#2
int mono_snap[4 * I][4 * J][4 * K];
double mono_evolve[4 * K], anti_mono_evolve[4 * K];/*This is the array of monopole and antimonopole occupation rate per layer, for one snapshot*/
double e_sample, mono_sample[4 * K], anti_mono_sample[4 * K], total_mono_sample[4 * K];/*This is the statistical average of monopole occupation rate per layer, for each temperature*/
double b[3] = { 0,0,0 };/*external field*/
double b_prev[3] = { 0,0,0 };/*external field*/
double M[3] = { 0,0,0 };/*magnetization*/
double M_prev[3] = { 0,0,0 };

void SSF_evolve()/*This function performs spin flip attempt for the entire system for one time, in a random sequence*/
{
	int i, j, k, rnd = 0;
	double dE = 0.0;
	double dE_sum = 0.0;

	rnd = random_int_myrand(myrand(seed), N_SEED - 1);
	for (int ijk = 0; ijk < total_spin; ijk++)
	{
		i = seed_i[ijk][rnd];
		j = seed_j[ijk][rnd];
		k = seed_k[ijk][rnd];
		dE = local_dE(s_cur[i][j][k], i, j, k);

		if (dE < 1e-7 || myrand(seed) < exp((-1.0) * dE / T))
		{
			s_cur[i][j][k] = -s_cur[i][j][k];
			dE_sum += dE;																																																																																									
		}
	}
	cur_energy += (dE_sum / total_spin);
}


void SSF_evolve_random()/*This function performs spin flip attempt for the entire system for one time, in a random sequence*/
{
	int i, j, k, rnd = 0;
	double dE = 0.0;
	double dE_sum = 0.0;

	for (int ijk = 0; ijk < total_spin; ijk++)
	{
		rnd = random_int_myrand(myrand(seed), N_SEED - 1);
		i = seed_i[ijk][rnd];
		j = seed_j[ijk][rnd];
		k = seed_k[ijk][rnd];
		dE = local_dE(s_cur[i][j][k], i, j, k);
		if (dE < 1e-7 || myrand(seed) < exp((-1.0) * dE / T))
		{
			s_cur[i][j][k] = -s_cur[i][j][k];
			dE_sum += dE;																																																																																									
		}
	}
	cur_energy += (dE_sum / total_spin);
}

void SSF_evolve_ground()/*This function performs spin flip attempt for the entire system for one time, in a random sequence*/
{
	int i, j, k, rnd = 0;
	double dE = 0.0;
	double dE_sum = 0.0;

	rnd = random_int_myrand(myrand(seed), N_SEED - 1);
	for (int ijk = 0; ijk < I * J * K * 16; ijk++)
	{
		i = seed_i[ijk][rnd];
		j = seed_j[ijk][rnd];
		k = seed_k[ijk][rnd];
		dE = local_dE(s_cur[i][j][k], i, j, k);
		if (dE < 1e-7)
		{
			s_cur[i][j][k] *= -1;
			dE_sum += dE;
		}
	}
	cur_energy += dE_sum / total_spin;
}

void WLA_algo(int i0, int j0, int k0, int tetratype0, int* i, int* j, int* k, double* dE)
/*This is algorithm function, input is a specific coordinate of a type_0 Dy spin as well as the tetratype.
 (type 1 for the one with displacement 1/2,1/2,1/2 from the type_0 spin and type -1 for the one with displacement
 -1/2, -1/2, -1/2 from the type 0 spin.) */
{
	i[0] = i0;
	j[0] = j0;
	k[0] = k0;

	int tetratype = tetratype0;/*This records the type of a specific tetrahedra, 1 or -1*/

	double mindE; /*find the smallest dE for a specific tetrahedra*/
	double sigmadE = 0.0;/*stores the total energy change in the chain*/
	int spin_select = 0;
	int prev_spin_select = 0;

	loop_step = 0;/*record the number of steps*/
	smallLoop_begin = 0;

	/*first tetrahedra*/
	loop_case = 6;

	tetra_info_update(i, j, k, loop_step, tetratype);

	tetra_rearrange(i, j, k, tetratype);

	spin_select = random_int_myrand(myrand(seed), 3);
	prev_spin_select = spin_select;

	loop_dE[0] = local_dE(s_cur[i[spin_select]][j[spin_select]][k[spin_select]], i[spin_select], j[spin_select], k[spin_select]);
	sigmadE = loop_dE[0];/*store this number into the total energy change*/

	spin_info_update(i, j, k, spin_select, loop_step);

	/* Move on! */
	tetratype *= -1;
	loop_step++;

	tetra_coordinate(i, j, k, spin_select, tetratype);
	tetra_info_update(i, j, k, loop_step, tetratype);

	/*Now comes the loop chain!!*/
	while (1)
	{
		tetra_rearrange(i, j, k, tetratype);

		// Choose a spin to flip
		for (int q = 0; q < 4; q++)
		{
			if (q == prev_spin_select)
			{
				dE[q] = 1e4;
			}
			else
			{
				dE[q] = local_dE(s_cur[i[q]][j[q]][k[q]], i[q], j[q], k[q]);
			}
		}
		mindE = min4(dE[0], dE[1], dE[2], dE[3]);

		do
		{
			spin_select = random_int_myrand(myrand(seed), 3);
		} while ((dE[spin_select] - mindE) > 1e-7);

		prev_spin_select = spin_select;
		mindE = dE[spin_select];
		loop_dE[loop_step] = mindE;
		sigmadE = sigmadE + mindE;

		spin_info_update(i, j, k, spin_select, loop_step);

		tetratype *= -1;

		tetra_coordinate(i, j, k, spin_select, tetratype);
		tetra_info_update(i, j, k, loop_step + 1, tetratype);

		if (tetra[i[0]][j[0]][k[0]][(tetratype + 1) / 2] == 2) //case2, loop formed.
		{
			loop_case = 2;
			break;
		}

		if (sigmadE <= 1e-7 || myrand(seed) <= exp((-1) * sigmadE / T)) // case0, favorable energy
			//if (sigmadE <= 1e-7)
		{
			loop_case = 0;
			break;
		}

		if (sigmadE >= threshold)// case1, doomed to fail
		{
			loop_case = 1;
			break;
		}
		loop_step++;
	}

	// End phase
	clear_tetra(loop_step + 1);

	if (loop_case == 0)
	{
		sigmadE /= total_spin;
		case0++;
	}
	else if (loop_case == 1)
	{
		clear_spinflip(0, loop_step);
		sigmadE = 0.0;
		case1++;
	}
	else if (loop_case == 2) // loop_case == 2, loop formed
	{
		if (loop_tetra_i[0] == loop_tetra_i[loop_step + 1] && loop_tetra_j[0] == loop_tetra_j[loop_step + 1] && loop_tetra_k[0] == loop_tetra_k[loop_step + 1] && loop_tetra_type[0] == loop_tetra_type[loop_step + 1]) // Big loop
		{
			if (sigmadE <= 1e-7 || myrand(seed) <= exp((-1.0) * sigmadE / T))
				//if (sigmadE <= 1e-7)
			{
				sigmadE /= total_spin;
				case2++;
			}
			else
			{
				clear_spinflip(0, loop_step);
				sigmadE = 0.0;
				case3++;
			}
		}
		else // Small loop
		{
			loop_case = 3; // Small loop (debugging purpose)
			sigmadE_smallLoop(loop_step + 1, sigmadE); // corrected sigmadE, tail's dE subtracted
			clear_spinflip(0, smallLoop_begin - 1); // -1, because the end of tail is (smallLoop_begin - 1)th spin
			double post_small = E_init();
			double sigmadE_small = post_small - cur_energy;
			if (sigmadE_small <= 1e-7 || myrand(seed) <= exp((-1) * (sigmadE_small * total_spin) / T)) // dE < 0, accept change minus tail
				//if (sigmadE_small <= 1e-7)
			{
				sigmadE = sigmadE_small;
				case2++;
			}
			else // dE > 0, this is equivalent to loop_case = 1
			{
				clear_spinflip(smallLoop_begin, loop_step);
				sigmadE = 0.0;
				case3++;
			}
		}
	}
	else
	{
	}
	cur_energy += sigmadE;
	return;
}

void WLA_algo_ground(int i0, int j0, int k0, int tetratype0, int* i, int* j, int* k, double* dE)
/*This is algorithm function, input is a specific coordinate of a type_0 Dy spin as well as the tetratype.
 (type 1 for the one with displacement 1/2,1/2,1/2 from the type_0 spin and type -1 for the one with displacement
 -1/2, -1/2, -1/2 from the type 0 spin.) */
{
	i[0] = i0;
	j[0] = j0;
	k[0] = k0;

	int tetratype = tetratype0;/*This records the type of a specific tetrahedra, 1 or -1*/

	double mindE; /*find the smallest dE for a specific tetrahedra*/
	double sigmadE = 0.0;/*stores the total energy change in the chain*/
	int spin_select = 0;
	int prev_spin_select = 0;

	loop_step = 0;/*record the number of steps*/
	smallLoop_begin = 0;

	/*first tetrahedra*/
	loop_case = 6;

	tetra_info_update(i, j, k, loop_step, tetratype);

	tetra_rearrange(i, j, k, tetratype);

	spin_select = random_int_myrand(myrand(seed), 3);
	prev_spin_select = spin_select;

	loop_dE[0] = local_dE(s_cur[i[spin_select]][j[spin_select]][k[spin_select]], i[spin_select], j[spin_select], k[spin_select]);
	sigmadE = loop_dE[0];/*store this number into the total energy change*/

	spin_info_update(i, j, k, spin_select, loop_step);

	/* Move on! */
	tetratype *= -1;
	loop_step++;

	tetra_coordinate(i, j, k, spin_select, tetratype);
	tetra_info_update(i, j, k, loop_step, tetratype);

	/*Now comes the loop chain!!*/
	while (1)
	{
		tetra_rearrange(i, j, k, tetratype);

		// Choose a spin to flip
		for (int q = 0; q < 4; q++)
		{
			if (q == prev_spin_select)
			{
				dE[q] = 1e4;
			}
			else
			{
				dE[q] = local_dE(s_cur[i[q]][j[q]][k[q]], i[q], j[q], k[q]);
			}
		}
		mindE = min4(dE[0], dE[1], dE[2], dE[3]);

		do
		{
			spin_select = random_int_myrand(myrand(seed), 3);
		} while ((dE[spin_select] - mindE) > 1e-7);

		prev_spin_select = spin_select;
		mindE = dE[spin_select];
		loop_dE[loop_step] = mindE;
		sigmadE = sigmadE + mindE;

		spin_info_update(i, j, k, spin_select, loop_step);

		tetratype *= -1;

		tetra_coordinate(i, j, k, spin_select, tetratype);
		tetra_info_update(i, j, k, loop_step + 1, tetratype);

		if (tetra[i[0]][j[0]][k[0]][(tetratype + 1) / 2] == 2) //case2, loop formed.
		{
			loop_case = 2;
			break;
		}

		if (sigmadE <= 1e-7) // case0, favorable energy
			//if (sigmadE <= 1e-7)
		{
			loop_case = 0;
			break;
		}

		if (sigmadE >= threshold)// case1, doomed to fail
		{
			loop_case = 1;
			break;
		}
		loop_step++;
	}

	// End phase
	clear_tetra(loop_step + 1);

	if (loop_case == 0)
	{
		sigmadE /= total_spin;
		case0++;
	}
	else if (loop_case == 1)
	{
		clear_spinflip(0, loop_step);
		sigmadE = 0.0;
		case1++;
	}
	else if (loop_case == 2) // loop_case == 2, loop formed
	{
		if (loop_tetra_i[0] == loop_tetra_i[loop_step + 1] && loop_tetra_j[0] == loop_tetra_j[loop_step + 1] && loop_tetra_k[0] == loop_tetra_k[loop_step + 1] && loop_tetra_type[0] == loop_tetra_type[loop_step + 1]) // Big loop
		{
			if (sigmadE <= 1e-7)
				//if (sigmadE <= 1e-7)
			{
				sigmadE /= total_spin;
				case2++;
			}
			else
			{
				clear_spinflip(0, loop_step);
				sigmadE = 0.0;
				case3++;
			}
		}
		else // Small loop
		{
			loop_case = 3; // Small loop (debugging purpose)
			sigmadE_smallLoop(loop_step + 1, sigmadE); // corrected sigmadE, tail's dE subtracted
			clear_spinflip(0, smallLoop_begin - 1); // -1, because the end of tail is (smallLoop_begin - 1)th spin
			double post_small = E_init();
			double sigmadE_small = post_small - cur_energy;
			if (sigmadE_small <= 1e-7) // dE < 0, accept change minus tail
				//if (sigmadE_small <= 1e-7)
			{
				sigmadE = sigmadE_small;
				case2++;
			}
			else // dE > 0, this is equivalent to loop_case = 1
			{
				clear_spinflip(smallLoop_begin, loop_step);
				sigmadE = 0.0;
				case3++;
			}
		}
	}
	else
	{
	}
	cur_energy += sigmadE;
	return;
}

void WLA_evolve(int* ijk, double* dE)/*This function performs loop attempt for the entire system for one time, in a random sequence*/
{
	int* i = ijk;
	int* j = i + 4;
	int* k = j + 4;

	case0 = 0;
	case1 = 0;
	case2 = 0;
	case3 = 0;

	int rnd = random_int_myrand(myrand(seed), N_SEED - 1);
	for (int ijk = 0; ijk < I * J * K * 4 * 2; ijk++)
	{
		int i0 = loop_seed_i[ijk][rnd];
		int j0 = loop_seed_j[ijk][rnd];
		int k0 = loop_seed_k[ijk][rnd];
		int d0 = loop_seed_d[ijk][rnd];
		if (d0 == 0)
		{
			d0 = -1;
		}
		WLA_algo(i0, j0, k0, d0, i, j, k, dE);
	}
	//cout << "accepted worm " << case0 << "\t" << "rejected worm " << case1 << "\t" << "accepted loop " << case2 << "\t" << "rejected loop " << case3 << "\t" << endl;
	return;
}

void WLA_evolve_ground(int* ijk, double* dE)/*This function performs loop attempt for the entire system for one time, in a random sequence*/
{
	int* i = ijk;
	int* j = i + 4;
	int* k = j + 4;

	case0 = 0;
	case1 = 0;
	case2 = 0;
	case3 = 0;

	int rnd = random_int_myrand(myrand(seed), N_SEED - 1);
	for (int ijk = 0; ijk < I * J * K * 4 * 2; ijk++)
	{
		int i0 = loop_seed_i[ijk][rnd];
		int j0 = loop_seed_j[ijk][rnd];
		int k0 = loop_seed_k[ijk][rnd];
		int d0 = loop_seed_d[ijk][rnd];
		if (d0 == 0)
		{
			d0 = -1;
		}
		WLA_algo_ground(i0, j0, k0, d0, i, j, k, dE);
	}
	//cout << "accepted worm " << case0 << "\t" << "rejected worm " << case1 << "\t" << "accepted loop " << case2 << "\t" << "rejected loop " << case3 << "\t" << endl;
	return;
}

double conductivity_evolve(int* ijk, double* dE)
{
	const static int N_prepare = (int)(1.0 / ac_freq);

	double prior_energy = cur_energy;
	copy_spin();

	double work = 0.0;
	double sigma = 0.0; // conductivity

	int step1 = 0;
	int step2 = 0;
	while (step1 < N_SHUFFLE) {
		b[0] = 0.0;
		//b[1] = 0.0;
		//b[2] = 0.0;
		cur_energy = E_init();

		step2 = 0;

		while (step2 < N_prepare) {
			b[0] = b0 * sin(2 * pi * ac_freq * step2);
			//b[1] = b1 * sin(2*pi*ac_freq*step2);
			//b[2] = b2 * sin(2*pi*ac_freq*step2);
			cur_energy = E_init();
			SSF_evolve();
			step2++;
		}
		b_prev[0] = b[0];
		//b_prev[1] = b[1];
		//b_prev[2] = b[2];
		M_init();
		M_prev[0] = M[0];
		M_prev[1] = M[1];
		M_prev[2] = M[2];

		step2 = 0;

		while (step2 < N_SAMPLE3) {
			b[0] = b0 * sin(2 * pi * ac_freq * step2);
			//b[1] = b1 * sin(2*pi*ac_freq*step2);
			//b[2] = b2 * sin(2*pi*ac_freq*step2);
			cur_energy = E_init();
			SSF_evolve();
			M_init();
			work += ((b[0] + b_prev[0]) * (M[0] - M_prev[0]) + (b[1] + b_prev[1]) * (M[1] - M_prev[1]) + (b[2] + b_prev[2]) * (M[2] - M_prev[2])) / 2;
			b_prev[0] = b[0];
			//b_prev[1] = b[1];
			//b_prev[2] = b[2];
			M_prev[0] = M[0];
			M_prev[1] = M[1];
			M_prev[2] = M[2];
			step2++;
		}
		step1++;
	}
	sigma = work * 2 / ((N_SHUFFLE * N_SAMPLE3) * (b0 * b0 + b1 * b1 + b2 * b2));

	cur_energy = prior_energy;
	copy_spin_2();

	return sigma;
}

double conductivity_evolve_ground(int* ijk, double* dE)
{
	const static int N_prepare = (int)(1.0 / ac_freq);

	double prior_energy = cur_energy;
	copy_spin();

	double work = 0.0;
	double sigma = 0.0; // conductivity

	int step1 = 0;
	int step2 = 0;
	while (step1 < N_SHUFFLE) {
		b[0] = 0.0;
		//b[1] = 0.0;
		//b[2] = 0.0;
		cur_energy = E_init();
		//WLA_evolve_ground(ijk,dE);

		step2 = 0;

		while (step2 < N_prepare) {
			b[0] = b0 * sin(2 * pi * ac_freq * step2);
			//b[1] = b1 * sin(2*pi*ac_freq*step2);
			//b[2] = b2 * sin(2*pi*ac_freq*step2);
			cur_energy = E_init();
			SSF_evolve_ground();
			step2++;
		}
		b_prev[0] = b[0];
		//b_prev[1] = b[1];
		//b_prev[2] = b[2];
		M_init();
		M_prev[0] = M[0];
		M_prev[1] = M[1];
		M_prev[2] = M[2];

		step2 = 0;

		while (step2 < N_SAMPLE3) {
			b[0] = b0 * sin(2 * pi * ac_freq * step2);
			//b[1] = b1 * sin(2*pi*ac_freq*step2);
			//b[2] = b2 * sin(2*pi*ac_freq*step2);
			cur_energy = E_init();
			SSF_evolve_ground();
			M_init();
			work += ((b[0] + b_prev[0]) * (M[0] - M_prev[0]) + (b[1] + b_prev[1]) * (M[1] - M_prev[1]) + (b[2] + b_prev[2]) * (M[2] - M_prev[2])) / 2;
			b_prev[0] = b[0];
			//b_prev[1] = b[1];
			//b_prev[2] = b[2];
			M_prev[0] = M[0];
			M_prev[1] = M[1];
			M_prev[2] = M[2];
			step2++;
		}
		step1++;
	}
	sigma = work * 2 / ((N_SHUFFLE * N_SAMPLE3) * (b0 * b0 + b1 * b1 + b2 * b2));

	cur_energy = prior_energy;
	copy_spin_2();

	return sigma;
}

void sample(int* ijk, double* dE, double* result) /*This is the sampling function. One sampling contains a certain repeating steps of evolve() for stabilization, then a certain repeating steps of evolve() for statisitics*/
{
	const static double average_mono = N_SAMPLE2 * I * J * 2.0;

	ostringstream streamObj;
	streamObj << fixed;
	streamObj << setprecision(2);
	streamObj << (h_loc * 6);
	string strHloc = streamObj.str();
	ostringstream streamObj2;
	streamObj2 << fixed;
	streamObj2 << setprecision(4);
	streamObj2 << T;
	string strT = streamObj2.str();

	double E_sampling = 0.0;
	int cycle = 0;
	int step = 0;
	int k = 0;
	int n = 0;

	for (k = 0; k < 4 * K; k++) {
		mono_sample[k] = 0.0;
		anti_mono_sample[k] = 0.0;
	}

	while (cycle < N_SAMPLE1) {
		cycle++;
		WLA_evolve(ijk,dE);
		for (n = 0; n < stablize_SSF; n++) {
			SSF_evolve_random();
		}
		for (n = 0; n < stablize_SSF; n++) {
			SSF_evolve();
		}
	}

	//result[0] = cur_energy;

	cycle = 0;

	double Ene = 0;
	while (cycle < N_SAMPLE2) {
		cycle++;
		WLA_evolve(ijk,dE);
		for (n = 0; n < stablize_SSF; n++) {
			SSF_evolve_random();
		}
		for (n = 0; n < stablize_SSF; n++) {
			SSF_evolve();
		}
		E_sampling += cur_energy;
		Ene += E_init();
		mono();
		for (k = 0; k < 4 * K; k++) {
			mono_sample[k] += mono_evolve[k];
			anti_mono_sample[k] += anti_mono_evolve[k];
		}
	}
	Ene = Ene/N_SAMPLE2;

	// Construct the file name with H_loc value
    std::ostringstream fileNameStream;
    fileNameStream << "EnergyVsTemperature__h_loc=" << std::fixed << std::setprecision(1) << strHloc << ".txt";
    std::string fileName = fileNameStream.str();

    // Write Ene and T to the file
    std::ofstream outputFile(fileName, std::ios_base::app); // Open the file for appending
    if (outputFile.is_open()) {
        // Check if the file is empty
        outputFile.seekp(0, std::ios::end); // Move the file pointer to the end
        if (outputFile.tellp() == 0) { // If the file is empty
            outputFile << "Temperature\tEnergy" << std::endl; // Write the header
        }

        // Convert T to a string with 4 decimal places
        std::ostringstream streamObj;
        streamObj << std::fixed << std::setprecision(4) << T;
        std::string strT = streamObj.str();

        // Convert Ene to a string with 6 decimal places
        streamObj.str(""); // Clear the stringstream
        streamObj << std::fixed << std::setprecision(6) << Ene;
        std::string strEne = streamObj.str();

        // Write Ene and T to the file
        outputFile << strT << "\t" << strEne << std::endl;

        // Close the file
        outputFile.close();
    } else {
        // Print error message if file cannot be opened
        std::cerr << "Error: Could not open the file for writing!" << std::endl;
    }


	//result[1] = E_sampling / N_SAMPLE2; // Energy

	for (k = 0; k < 4 * K; k++) {
		mono_sample[k] = mono_sample[k] / average_mono;
		anti_mono_sample[k] = anti_mono_sample[k] / average_mono;
		total_mono_sample[k] = mono_sample[k] - anti_mono_sample[k];
	}

	std::ofstream outfile4;
	outfile4.open("Mono__h_loc=" + strHloc + "_T=" + strT + ".txt", std::ios_base::app);
	outfile4 << "Layer\t" << "total\t" << "mono\t" << "antimono" << endl;

	for (int k = 0; k < 4 * K; k++)
	{
		outfile4 << k << "\t" << total_mono_sample[k] << "\t" << mono_sample[k] << "\t" << anti_mono_sample[k] << "\t" << endl;
	}

	cout << "T = " << T << endl;

	/*result[2] = conductivity_evolve(ijk, dE);
	b[0] = 0.0;
	b[1] = 0.0;
	b[2] = 0.0;
	cur_energy = E_init();
	b_prev[0] = 0.0;
	b_prev[1] = 0.0;
	b_prev[2] = 0.0;
	*/

	return;
}

void sample_ground(int* ijk, double* dE, double* result) /*This is the sampling function. One sampling contains a certain repeating steps of evolve() for stabilization, then a certain repeating steps of evolve() for statisitics*/
{
	const static double average_mono = N_SAMPLE2 * I * J * 2.0;

	ostringstream streamObj;
	streamObj << fixed;
	streamObj << setprecision(2);
	streamObj << (h_loc * 6);
	string strHloc = streamObj.str();
	ostringstream streamObj2;
	streamObj2 << fixed;
	streamObj2 << setprecision(4);
	streamObj2 << T;
	string strT = streamObj2.str();

	double E_sampling = 0.0;
	int cycle = 0;
	int step = 0;
	int k = 0;
	int n = 0;

	for (k = 0; k < 4 * K; k++) {
		mono_sample[k] = 0.0;
		anti_mono_sample[k] = 0.0;
	}

	while (cycle < N_SAMPLE1) {
		cycle++;
		//WLA_evolve_ground(ijk, dE);
		for (n = 0; n < stablize_SSF; n++) {
			step++;
			SSF_evolve_ground();
		}
	}

	result[0] = cur_energy;

	cycle = 0;

	while (cycle < N_SAMPLE2) {
		cycle++;
		//WLA_evolve_ground(ijk, dE);
		for (n = 0; n < stablize_SSF; n++) {
			SSF_evolve_ground();
		}
		SSF_evolve_ground();
		E_sampling += cur_energy;
		mono();
		for (k = 0; k < 4 * K; k++) {
			mono_sample[k] += mono_evolve[k];
			anti_mono_sample[k] += anti_mono_evolve[k];
		}
	}

	result[1] = E_sampling / N_SAMPLE2; // Energy

	for (k = 0; k < 4 * K; k++) {
		mono_sample[k] = mono_sample[k] / average_mono;
		anti_mono_sample[k] = anti_mono_sample[k] / average_mono;
		total_mono_sample[k] = mono_sample[k] - anti_mono_sample[k];
	}

	std::ofstream outfile4;
	outfile4.open("Mono__h_loc=" + strHloc + "_T=" + strT + ".txt", std::ios_base::app);
	outfile4 << "Layer\t" << "total\t" << "mono\t" << "antimono" << endl;

	for (int k = 0; k < 4 * K; k++)
	{
		outfile4 << k << "\t" << total_mono_sample[k] << "\t" << mono_sample[k] << "\t" << anti_mono_sample[k] << "\t" << endl;
	}

	cout << "T = " << T << endl;

	mono_snapshot();

	/*result[2] = conductivity_evolve_ground(ijk, dE);
	b[0] = 0.0;
	b[1] = 0.0;
	b[2] = 0.0;*/
	cur_energy = E_init();
	/*b_prev[0] = 0.0;
	b_prev[1] = 0.0;
	b_prev[2] = 0.0;*/

	return;
}

void sequence()
{
	ostringstream streamObj;
	streamObj << fixed;
	streamObj << setprecision(2);
	streamObj << (h_loc * 6);
	string strHloc = streamObj.str();
	ostringstream streamObj2;
	streamObj2 << fixed;
	streamObj2 << setprecision(4);
	streamObj2 << T;
	string strT = streamObj2.str();

	ofstream outfile;
	outfile.open("Energy__h_loc=" + strHloc + ".txt", std::ios_base::app);
	outfile << "Temperature\t" << "Energy" << endl;

	std::ofstream outfile2;
	outfile2.open("Pre-sampling_Energy__h_loc=" + strHloc + ".txt", std::ios_base::app);
	outfile2 << "Temperature\t" << "Energy" << endl;

	ofstream outfile3;
	outfile3.open("n2D__h_loc=" + strHloc + ".txt", std::ios_base::app);
	outfile3 << "Temperature\t" << "total\t" << "mono\t" << "antimono" << endl;

	std::ofstream outfile4;
	outfile4.open("transport__h_loc=" + strHloc + ".txt", std::ios_base::app);
	outfile4 << "Temperature\t" << "conductivity(dm/dt, dm per I*J)\t" << endl;

	int* ijk = new int[3 * 4];
	double* dE = new double[4];
	double* result = new double[3];

	double mono_n2D = 0.0;
	double anti_mono_n2D = 0.0;
	double total_mono_n2D = 0.0;

	for (int j = 0; j < 3; j++) {
		b[j] = 0.0;
		b_prev[j] = 0.0;
		M[j] = 0.0;
	}

	for (T = T_init; T > T_end; T = T / T_step) {
		auto start = chrono::steady_clock::now();

		sample(ijk, dE, result);
		outfile << T << "\t" << result[1] << endl;
		outfile2 << T << "\t" << result[0] << endl;
		outfile4 << T << "\t" << result[2] << endl;
		print_sII();

		mono_n2D = 0.0;
		anti_mono_n2D = 0.0;
		total_mono_n2D = 0.0;

		for (int kk = Ir_end + 1; kk < Ti_end; kk++) {
			mono_n2D += mono_sample[kk];
			anti_mono_n2D += anti_mono_sample[kk];
			total_mono_n2D += (mono_sample[kk] - anti_mono_sample[kk]);
		}

		outfile3 << T << "\t" << total_mono_n2D << "\t" << mono_n2D << "\t" << anti_mono_n2D << endl;

		auto end = chrono::steady_clock::now();
		cout << "Elapsed time : "
			<< chrono::duration_cast<chrono::milliseconds>(end - start).count()
			<< " ms" << endl;
	}

	/* Final Temperature */
	/*T = 0.0;
	sample_ground(ijk, dE, result);
	outfile << T << "\t" << result[1] << endl;
	outfile2 << T << "\t" << result[0] << endl;
	outfile4 << T << "\t" << result[2] << endl;
	print_sII();*/

	mono_n2D = 0.0;
	anti_mono_n2D = 0.0;
	total_mono_n2D = 0.0;

	for (int kk = Ir_end + 1; kk < Ti_end; kk++) {
		mono_n2D += mono_sample[kk];
		anti_mono_n2D += anti_mono_sample[kk];
		total_mono_n2D += (mono_sample[kk] - anti_mono_sample[kk]);
	}

	outfile3 << T << "\t" << total_mono_n2D << "\t" << mono_n2D << "\t" << anti_mono_n2D << endl;

	delete[] ijk;
	delete[] dE;
	delete[] result;
	return;
}


void read_spin_data(const std::string& filename) {
	std::ifstream file(filename);
	std::string line;
	int count = 0;

	if (!file.is_open()) {
		std::cerr << "Error opening file: " << filename << std::endl;
		return;
	}

	// Clear previous data
	loaded_i.clear();
	loaded_j.clear();
	loaded_k.clear();

	while (std::getline(file, line)) {
		if (line.empty() || line[0] == '#') {
			continue; // Skip empty lines and comments
		}

		std::istringstream iss(line);
		int i, j, k;
		double value;

		if (iss >> i >> j >> k >> value) {
			// Check if the indices are within bounds
			if (i >= 0 && i < 4 * I && j >= 0 && j < 4 * J && k >= 0 && k < 4 * K) {
				s_cur[i][j][k] = static_cast<int>(value);
				// Store the indices
				loaded_i.push_back(i);
				loaded_j.push_back(j);
				loaded_k.push_back(k);
				count++;
			}
			else {
				std::cerr << "Index out of bounds: " << i << " " << j << " " << k << std::endl;
			}
		}
	}

	file.close();
	std::cout << "Read " << count << " data points from " << filename << std::endl;

	// Print the first 5 loaded data points
	std::cout << "First 5 loaded data points:" << std::endl;
	for (int n = 0; n < std::min(5, count); ++n) {
		std::cout << "i: " << loaded_i[n]
			<< ", j: " << loaded_j[n]
			<< ", k: " << loaded_k[n]
			<< ", s_cur: " << s_cur[loaded_i[n]][loaded_j[n]][loaded_k[n]]
			<< std::endl;
	}
}




double sus()
{
	int step = 0;
	double sus_result = 0;
	//double sus1;
	double M_prev;
	M_init();
	M_prev=M[0]; //The system might start with non-zero M, due to fluctuation. The system might be stuck as well.
	b[0] = b0; //TURN ON MAGNETIC FIELD
	std::ostringstream oss;
	/*std::ofstream outfile10;
	outfile10.open("M_convergenceTest.txt", std::ios_base::app);
	outfile10 << "N_SUS_STABLE\t" << "M[0]-M_prev\t" << std::endl;*/
	/*std::ofstream outfile12;
	outfile12.open("M-asus-result_convergenceTest.txt", std::ios_base::app);*/
	for (step = 0; step < N_SUS_STABLE; step++) //This is to stabilize
	{
		SSF_evolve();
		//M_init(); //get total magnetization along x-axis in M[0]
		//sus1 = (M[0]-M_prev); //add those field-induced change in M[0] for each step
		// Print 
		/*std::cout << "ConvergenceTest" << std::endl;
		std::cout << "N: " << step
		<< ", M[0]-M_prev " << sus1
		<< std::endl;*/
		//outfile10 << step << "\t" << sus1 << std::endl;
	}
	for (step = 0; step < N_SUS_SAMPLE; step++) //This is to take M data
	{
		M_init(); //get total magnetization along x-axis in M[0]
		sus_result += (M[0]-M_prev); //add those field-induced change in M[0] for each step
		/*std::cout << "ConvergenceTest" << std::endl;
		std::cout << "N: " << step
		<< ", M[0]-M_prev " << M[0]-M_prev
		<< std::endl;*/
		//outfile10 << step << "\t" << M[0]-M_prev << std::endl;
		SSF_evolve();
	}
	sus_result = sus_result / N_SUS_SAMPLE / b[0]; //taking averages of those M[0] and divide by field.
	b[0]=0; //TURN OFF MAGNETIC FIELD
	//outfile12 << N_SUS_SAMPLE << "\t" << sus_result << std::endl;
	return sus_result;

}




int main()
{
	/*cout << "what is h_loc? (h_loc/6)" << endl;
	cin >> h_loc;*/

	/*cout << "h_loc is " << h_loc << endl;*/
	h_loc = 8.46;
	h_loc = h_loc / 6.0;
	double Ener;
	int* ijk = new int[3 * 4];
	double* dE = new double[4];
	double* result = new double[3];
	double sus_average;
	//double sus2;
	//double Enn;
	int rnd = random_int_myrand(myrand(seed), N_SEED - 1);


	/* Initialization */
	init_info();

	init_lattice();
	if (pure_DIO) init_h_loc_2();
	else init_h_loc();

	//init_spin();
	init_seed();
	init_loop_seed();



	std::string filename;

	// Prepare to format T value with 4 decimal places
	std::ostringstream oss;
	/*std::ofstream outfile11;
	outfile11.open("M-global_convergenceTest.txt", std::ios_base::app);
	outfile11 << "N\t" << "sus\t" << std::endl;*/
	std::ofstream outfile10;
	outfile10.open("M_aSUSvsN.txt", std::ios_base::app);
	outfile10 << "N\t" << "susAverage\t" << std::endl;
	for (T = T_init; T > T_end; T /= T_step) {		
		// Format T value to match the filename format (4 decimal places)
		oss.str("");  // Clear the stream
		oss << "spin" << std::fixed << std::setprecision(4) << T << ".txt";
		filename = oss.str();
		// Attempt to read the spin data from the formatted filename
		read_spin_data(filename);
		sus_average = 0;
		for(int n_sus_states=0;n_sus_states<N_SUS_STATES;n_sus_states++)
			{
			int n = 0;			//Other students sus calculation
	
			WLA_evolve(ijk,dE);  
			for (n = 0; n < stablize_SSF; n++) {
				SSF_evolve_random();
			}
			for (n = 0; n < stablize_SSF; n++) {
				SSF_evolve();
			}

			for (int ijk2 = 0; ijk2 < I * J * K * 4 * 2; ijk2++)
			{
				int i0 = loop_seed_i[ijk2][rnd];
				int j0 = loop_seed_j[ijk2][rnd];
				int k0 = loop_seed_k[ijk2][rnd];
				s_trans[i0][j0][k0] = s_cur[i0][j0][k0];
			}
			
			//sus2 = sus();
			/*std::cout << "ConvergenceTest" << std::endl;
			std::cout << "N: " << n_sus_states
			<< ", sus_average " << sus2
			<< std::endl;*/
			//outfile11 << n_sus_states << "\t" << sus2 << std::endl;



			sus_average += sus();
			for (int ijk2 = 0; ijk2 < I * J * K * 4 * 2; ijk2++)
			{
				int i0 = loop_seed_i[ijk2][rnd];
				int j0 = loop_seed_j[ijk2][rnd];
				int k0 = loop_seed_k[ijk2][rnd];
				s_cur[i0][j0][k0] = s_trans[i0][j0][k0];
			}	


			/*Enn = E_init();
			outfile10 << n_sus_states << "\t" << Enn << std::endl;*/	

		}
		sus_average = sus_average/N_SUS_STATES;   //Average out of overall sus-result
		outfile10 << T << "\t" << sus_average << std::endl;






	}
	

	/* Monte Carlo Run */
	//sequence();

	system("pause");
	return 0;
}






/* Function definition */
void init_info()
{
	ostringstream streamObj;
	streamObj << fixed;
	streamObj << setprecision(2);
	streamObj << (h_loc * 6);
	string strHloc = streamObj.str();

	ofstream outfile;
	outfile.open("Information__h_loc=" + strHloc + ".txt", std::ios_base::app);
	outfile << "h_loc is " << (h_loc * 6.0) << endl;
	outfile << "N_SAMPLE1 is " << N_SAMPLE1 << endl;
	outfile << "N_SAMPLE2 is " << N_SAMPLE2 << endl;
	outfile << "1Cycle consists of 1 WLA + " << stablize_SSF << " SSF stablization + 1 SSF data acquisition" << endl;
	outfile << "N_SAMPLE3 (conductivity) is " << N_SAMPLE3 << endl;
	outfile << "N_SHUFFLE (conductivity) is " << N_SHUFFLE << endl;
	outfile << "B_field's frequency is " << ac_freq << endl;
	outfile << "B_field's magnitude is " << "(" << b0 << "," << b1 << "," << b2 << ")" << endl;
	outfile << "Temperature_range is " << T_init << "~" << T_end << endl;
	outfile << "Temperature_step is " << T_step << endl;
	outfile << "Cell dimension is " << "(" << I << "," << J << "," << K << ")" << endl;
	if (pure_DIO) {
		outfile << "This is pure DIO" << endl;
	}
	else if (h_loc == 0.0) {
		outfile << "This is pure DTO" << endl;
	}
	else {
		outfile << "DTO layer is " << (Ir_end + 1) << "~" << (Ti_end - 1) << endl;
	}
}

void init_lattice() /*This function initiate the lattice information of Dy2Ti2O7*/
{
	for (int i = 0; i < 4 * I; i++)
	{
		for (int j = 0; j < 4 * J; j++)
		{
			for (int k = 0; k < 4 * K; k++)
			{
				if ((i + k + j) % 2 == 1)
				{
					site[i][j][k] = 0;
				}
				else if (k % 2 == 0 && (i - j - k) % 4 == 0)
				{
					site[i][j][k] = 1;
				}
				else if (k % 2 == 1 && (i + j - k) % 4 == 0)
				{
					site[i][j][k] = 1;
				}
				else
				{
					site[i][j][k] = 2;
				}
				if (i % 2 == 0 && j % 2 == 0 && k % 2 == 0)
				{
					type[i][j][k] = 0;
				}
				else if (i % 2 == 0 && j % 2 == 1 && k % 2 == 1)
				{
					type[i][j][k] = 1;
				}
				else if (i % 2 == 1 && j % 2 == 0 && k % 2 == 1)
				{
					type[i][j][k] = 2;
				}
				else if (i % 2 == 1 && j % 2 == 1 && k % 2 == 0)
				{
					type[i][j][k] = 3;
				}
			}
		}
	}
}

void init_h_loc()/*generating the h_loc array according to the heterostructure*/
{
	for (int i = 0; i < Ir_end - 1; i++)
	{
		H_loc[i] = AIAO_bot * h_loc * 6;
	}
	H_loc[Ir_end - 1] = AIAO_bot * h_loc * 4;
	H_loc[Ir_end] = AIAO_bot * h_loc * 2;

	for (int i = 4 * K - 1; i > Ti_end; i--)
	{
		H_loc[i] = AIAO_top * h_loc * 6;
	}
	H_loc[Ti_end] = AIAO_top * h_loc * 4;
	H_loc[Ti_end - 1] = AIAO_top * h_loc * 2;

}

void init_h_loc_2()/*This is h_loc of pure R2Ir2O7 material*/
{
	for (int i = 0; i < 4 * K; i++)
	{
		H_loc[i] = AIAO_bot * h_loc * 6;
	}
}

void init_spin()/*This function randomize the spin config initially at high temperature*/
{
	int random = 0;
	for (int i = 0; i < 4 * I; i++)
	{
		for (int j = 0; j < 4 * J; j++)
		{
			for (int k = 0; k < 4 * K; k++)
			{
				if (site[i][j][k] == 1)
				{
					random = random_int_myrand(myrand(seed), 1);
					if (random == 0) random = -1;
					s_cur[i][j][k] = random;
				}
			}
		}
	}
}

void init_seed()/*This function generates random sequences for single spin flipping*/
{
	int r_i, r_j, r_k;
	int seed_label[4 * I][4 * J][4 * K];
	int spin_num = I * J * K * 16;
	for (int n = 0; n < N_SEED; n++)
	{
		for (int i = 0; i < 4 * I; i++)
		{
			for (int j = 0; j < 4 * J; j++)
			{
				for (int k = 0; k < 4 * K; k++)
				{
					seed_label[i][j][k] = 0;
				}
			}
		}

		for (int ijk = 0; ijk < spin_num; ijk++)
		{
			r_i = random_int_myrand(myrand(seed), 4 * I - 1);
			r_j = random_int_myrand(myrand(seed), 4 * J - 1);
			r_k = random_int_myrand(myrand(seed), 4 * K - 1);
			while (seed_label[r_i][r_j][r_k] == 1 || site[r_i][r_j][r_k] != 1)
			{
				if (r_i != 4 * I - 1)
				{
					r_i++;
				}
				else if (r_j != 4 * J - 1)
				{
					r_i = 0;
					r_j++;
				}
				else if (r_k != 4 * K - 1)
				{
					r_i = 0;
					r_j = 0;
					r_k++;
				}
				else
				{
					r_j = 0;
					r_i = 0;
					r_k = 0;
				}
			}
			seed_label[r_i][r_j][r_k] = 1;
			seed_i[ijk][n] = r_i;
			seed_j[ijk][n] = r_j;
			seed_k[ijk][n] = r_k;
		}
	}
}

void init_loop_seed()
{
	int r_i, r_j, r_k, r_d;
	int seed_label_loop[4 * I][4 * J][4 * K][2];
	int spin_num = I * J * K * 4 * 2;
	for (int n = 0; n < N_SEED; n++)
	{
		for (int i = 0; i < 4 * I; i++)
		{
			for (int j = 0; j < 4 * J; j++)
			{
				for (int k = 0; k < 4 * K; k++)
				{
					seed_label_loop[i][j][k][0] = 0;
					seed_label_loop[i][j][k][1] = 0;
				}
			}
		}

		for (int ijk = 0; ijk < spin_num; ijk++)
		{
			r_i = random_int_myrand(myrand(seed), 4 * I - 1);
			r_j = random_int_myrand(myrand(seed), 4 * J - 1);
			r_k = random_int_myrand(myrand(seed), 4 * K - 1);
			r_d = random_int_myrand(myrand(seed), 1);
			while (seed_label_loop[r_i][r_j][r_k][r_d] == 1 || site[r_i][r_j][r_k] != 1 || type[r_i][r_j][r_k] != 0)
			{
				if (site[r_i][r_j][r_k] == 1 && type[r_i][r_j][r_k] == 0 && seed_label_loop[r_i][r_j][r_k][(r_d + 1) % 2] != 1)
				{
					r_d = (r_d + 1) % 2;
					break;
				}
				if (r_i != 4 * I - 1)
				{
					r_i++;
				}
				else if (r_j != 4 * J - 1)
				{
					r_i = 0;
					r_j++;
				}
				else if (r_k != 4 * K - 1)
				{
					r_i = 0;
					r_j = 0;
					r_k++;
				}
				else
				{
					r_j = 0;
					r_i = 0;
					r_k = 0;
				}
			}
			seed_label_loop[r_i][r_j][r_k][r_d] = 1;
			loop_seed_i[ijk][n] = r_i;
			loop_seed_j[ijk][n] = r_j;
			loop_seed_k[ijk][n] = r_k;
			loop_seed_d[ijk][n] = r_d;
		}
	}
}

// Call this at the end of every loop()
void clear_tetra(int step_end) // step_end = loop_step
{
	for (int l = 0; l < step_end + 1; l++)
	{
		int a = loop_tetra_i[l];
		int b = loop_tetra_j[l];
		int c = loop_tetra_k[l];
		int d = loop_tetra_type[l];
		tetra[a][b][c][(d + 1) / 2] = 0;
	}
	return;
}

// Call this when the worm/loop is unsatisfactory, and so all concomitant spin flips need to be canceled
void clear_spinflip(int step_begin, int step_end) // step_end = loop_step
{
	int a, b, c;
	for (int n = step_begin; n < step_end + 1; n++)
	{
		a = loop_i[n];
		b = loop_j[n];
		c = loop_k[n];
		s_cur[a][b][c] *= -1;
	}
	return;
}

// Obviously, this is for small loop. Call this to determine what the real dE is after taking out the tail.
void sigmadE_smallLoop(int step_end, double sigmadE) // step_end = loop_step
{
	int a = loop_tetra_i[step_end]; // I use a,b,c, aa,bb,cc,... just to make sure they don't clash with global variables
	int b = loop_tetra_j[step_end];
	int c = loop_tetra_k[step_end];
	int d = loop_tetra_type[step_end];
	int aa = loop_tetra_i[1];
	int bb = loop_tetra_j[1];
	int cc = loop_tetra_k[1];
	int dd = loop_tetra_type[1];
	//double sigmadE_small = sigmadE;
	int n = 1;

	while (aa != a || bb != b || cc != c || dd != d)
	{
		n++;
		aa = loop_tetra_i[n];
		bb = loop_tetra_j[n];
		cc = loop_tetra_k[n];
		dd = loop_tetra_type[n];
	}
	smallLoop_begin = n;
	return;
	/*
	 while (aa != a || bb != b || cc != c)
	 {
	 sigmadE_small = sigmadE_small - loop_dE[n - 1];
	 n++;
	 aa = loop_tetra_i[n];
	 bb = loop_tetra_j[n];
	 cc = loop_tetra_k[n];
	 }
	 // dE of the spin of the tetrahedral adjacent to the beginning tetrahedral of small loop cannot be simply subtracted, because NN energy calculation is different.
	 int aaa = loop_i[n - 1];
	 int bbb = loop_j[n - 1];
	 int ccc = loop_k[n - 1];
	 s[loop_i[n-2]][loop_j[n-2]][loop_k[n-2]] = -1*s[loop_i[n-2]][loop_j[n-2]][loop_k[n-2]];
	 sigmadE_small = sigmadE_small + local_dE(s[aaa][bbb][ccc], aaa, bbb, ccc);
	 //s[loop_i[n-1]][loop_j[n-1]][loop_k[n-1]] = -s[loop_i[n-1]][loop_j[n-1]][loop_k[n-1]];
	 s[loop_i[n-2]][loop_j[n-2]][loop_k[n-2]] = -1*s[loop_i[n-2]][loop_j[n-2]][loop_k[n-2]];
	 smallLoop_begin = n;
	 return sigmadE_small;
	 */
}

void print_lattice() /*This function print out the lattice info into a file*/
{
	int n = 0;
	std::ofstream outfile;
	outfile.open("lattice.txt", std::ios_base::app);
	outfile << "This is a file with lattice info." << endl;
	outfile << "Number\t" << "i\t" << "j\t" << "k\t" << "site\t" << "type\t" << endl;
	for (int i = 0; i < 4 * I; i++)
	{
		for (int j = 0; j < 4 * J; j++)
		{
			for (int k = 0; k < 4 * K; k++)
			{
				outfile << n << "\t" << i << "\t" << j << "\t" << k << "\t" << site[i][j][k] << "\t" << type[i][j][k] << "\t" << endl;
				n++;
			}
		}
	}
}

void print_s() /*This function print out the spin info and lattice info into a file*/
{
	int n = 0;
	std::ofstream outfile;
	outfile.open("original_spin" + std::to_string(T) + ".txt", std::ios_base::app);
	outfile << "Number\t" << "i\t" << "j\t" << "k\t" << "type\t" << "spin\t" << endl;
	for (int i = 0; i < 4 * I; i++)
	{
		for (int j = 0; j < 4 * J; j++)
		{
			for (int k = 0; k < 4 * K; k++)
			{
				if (site[i][j][k] == 1)
				{
					outfile << n << "\t" << i << "\t" << j << "\t" << k << "\t" << type[i][j][k] << "\t" << s_cur[i][j][k] << "\t" << endl;
					n++;
				}
			}
		}
	}
}

void print_sII()
{
	ostringstream streamObj;
	streamObj << fixed;
	streamObj << setprecision(4);
	streamObj << T;
	string strT = streamObj.str();

	ofstream outfile;
	outfile.open("spin" + strT + ".txt", ios_base::app);
	outfile << T << endl;
	for (int i = 0; i < 4 * I; i++)
	{
		for (int j = 0; j < 4 * J; j++)
		{
			for (int k = 0; k < 4 * K; k++)
			{
				if (site[i][j][k] == 1)
				{
					outfile << i << " " << j << " " << k << " " << s_cur[i][j][k] << endl;
				}
			}
		}
	}
}

double local_EJ(int sp, int i, int j, int k)
{
	double e = 0.0;
	int ip = i + 1, im = i - 1, jp = j + 1, jm = j - 1, kp = k + 1, km = k - 1;
	if (ip == 4 * I)
	{
		ip = 0;
	}
	if (im == -1)
	{
		im = 4 * I - 1;
	}
	if (jp == 4 * J)
	{
		jp = 0;
	}
	if (jm == -1)
	{
		jm = 4 * J - 1;
	}
	if (kp == 4 * K)
	{
		kp = 0;
	}
	if (km == -1)
	{
		km = 4 * K - 1;
	}
	if (type[i][j][k] == 0)
	{
		e += s_cur[i][jp][kp];
		e += s_cur[i][jm][km];
		e += s_cur[ip][j][kp];
		e += s_cur[im][j][km];
		e += s_cur[ip][jp][k];
		e += s_cur[im][jm][k];
	}
	if (type[i][j][k] == 1)
	{
		e += s_cur[i][jp][kp];
		e += s_cur[i][jm][km];
		e += s_cur[ip][j][km];
		e += s_cur[im][j][kp];
		e += s_cur[ip][jm][k];
		e += s_cur[im][jp][k];
	}
	if (type[i][j][k] == 2)
	{
		e += s_cur[i][jp][km];
		e += s_cur[i][jm][kp];
		e += s_cur[ip][j][kp];
		e += s_cur[im][j][km];
		e += s_cur[ip][jm][k];
		e += s_cur[im][jp][k];
	}
	if (type[i][j][k] == 3)
	{
		e += s_cur[i][jp][km];
		e += s_cur[i][jm][kp];
		e += s_cur[ip][j][km];
		e += s_cur[im][j][kp];
		e += s_cur[ip][jp][k];
		e += s_cur[im][jm][k];
	}
	e = e * sp * J_ex;
	return e;
}

double local_EH(int sp, int i, int j, int k) /*caculate external field energy*/
{
	if (b[0] == 0 && b[1] == 0 && b[2] == 0) return 0.0;

	double e = 0;
	if (type[i][j][k] == 0) /*Zeeman energy*/
	{
		e = e - sp * geometric * (-b[0] - b[1] - b[2]);
	}
	else if (type[i][j][k] == 1)
	{
		e = e - sp * geometric * (-b[0] + b[1] + b[2]);
	}
	else if (type[i][j][k] == 2)
	{
		e = e - sp * geometric * (b[0] - b[1] + b[2]);
	}
	else // (type[i][j][k] == 3)
	{
		e = e - sp * geometric * (b[0] + b[1] - b[2]);
	}
	e *= 6.71;
	return e;
}

double local_EH_loc(int sp, int i, int j, int k) /*caculate h_loc energy*/
{
	double e = 0.0;
	e = e - sp * H_loc[k];
	return e;
}

double local_dE(int sp, int i, int j, int k)
{
	double dE;
	double ej = 0.0, eh = 0.0, eh_loc = 0.0;
	ej = local_EJ(s_cur[i][j][k], i, j, k);
	eh = local_EH(s_cur[i][j][k], i, j, k);
	eh_loc = local_EH_loc(s_cur[i][j][k], i, j, k);
	dE = -2.0 * (ej + eh + eh_loc);
	return dE;
}


double E_init()
{
	double e = 0.0;
	int i, j, k;
	double ej = 0.0, eh = 0.0, eh_loc = 0.0;
	double ej_temp = 0.0, eh_temp = 0.0, eh_loc_temp = 0.0;
	for (int ijk = 0; ijk < I * J * K * 16; ijk++)
	{
		i = seed_i[ijk][0];
		j = seed_j[ijk][0];
		k = seed_k[ijk][0];
		ej = local_EJ(s_cur[i][j][k], i, j, k);
		eh = local_EH(s_cur[i][j][k], i, j, k);
		eh_loc = local_EH_loc(s_cur[i][j][k], i, j, k);
		//e = e + 0.5*ej + eh + eh_loc;
		ej_temp += 0.5 * ej;
		eh_temp += eh;
		eh_loc_temp += eh_loc;
	}
	//e /= total_spin;
	e = ej_temp + eh_temp + eh_loc_temp;
	e /= total_spin;
	return e;
}

void M_init()
{
	int static const spin = I * J * K * 16;
	double static const twoD = geometric / (I * J);
	int i, j, k;
	M[0] = 0.0;
	M[1] = 0.0;
	M[2] = 0.0;
	for (int ijk = 0; ijk < spin; ijk++)
	{
		i = seed_i[ijk][0];
		j = seed_j[ijk][0];
		k = seed_k[ijk][0];
		if (type[i][j][k] == 0)
		{
			M[0] -= s_cur[i][j][k];
			M[1] -= s_cur[i][j][k];
			M[2] -= s_cur[i][j][k];
		}
		if (type[i][j][k] == 1)
		{
			M[0] -= s_cur[i][j][k];
			M[1] += s_cur[i][j][k];
			M[2] += s_cur[i][j][k];
		}
		if (type[i][j][k] == 2)
		{
			M[0] += s_cur[i][j][k];
			M[1] -= s_cur[i][j][k];
			M[2] += s_cur[i][j][k];
		}
		if (type[i][j][k] == 3)
		{
			M[0] += s_cur[i][j][k];
			M[1] += s_cur[i][j][k];
			M[2] -= s_cur[i][j][k];
		}
	}
	M[0] *= twoD;
	M[1] *= twoD;
	M[2] *= twoD;
	return;
}


void mono()/*count the number of monopoles occupation rate per layer*/
{
	int i, j, k;
	for (int kk = 0; kk < 4 * K; kk++)
	{
		mono_evolve[kk] = 0;
		anti_mono_evolve[kk] = 0;
	}
	for (int ijk = 0; ijk < I * J * K * 16; ijk++)
	{
		i = seed_i[ijk][0];
		j = seed_j[ijk][0];
		k = seed_k[ijk][0];
		int ip = i + 1, im = i - 1, jp = j + 1, jm = j - 1, kp = k + 1, km = k - 1;
		if (ip == 4 * I)
		{
			ip = 0;
		}
		if (im == -1)
		{
			im = 4 * I - 1;
		}
		if (jp == 4 * J)
		{
			jp = 0;
		}
		if (jm == -1)
		{
			jm = 4 * J - 1;
		}
		if (kp == 4 * K)
		{
			kp = 0;
		}
		if (km == -1)
		{
			km = 4 * K - 1;
		}
		int sumI = 0;
		int sumII = 0;
		if (k % 2 == 0 && type[i][j][k] == 0 && site[i][j][k] == 1)
		{
			sumI = s_cur[i][j][k] + s_cur[ip][jp][k] + s_cur[ip][j][kp] + s_cur[i][jp][kp];
			sumII = s_cur[i][j][k] + s_cur[im][jm][k] + s_cur[im][j][km] + s_cur[i][jm][km];
			if (sumI > 0)
			{
				mono_evolve[kp] = mono_evolve[kp] + sumI / 2;
			}
			else if (sumI < 0)
			{
				anti_mono_evolve[kp] = anti_mono_evolve[kp] + sumI * -1 / 2;
			}
			else {}

			if (sumII > 0)
			{
				anti_mono_evolve[k] = anti_mono_evolve[k] + sumII / 2;
			}
			else if (sumII < 0)
			{
				mono_evolve[k] = mono_evolve[k] + sumII * -1 / 2;
			}
			else {}

		}
	}
}

void mono_snapshot()/*count the number of monopoles occupation rate per layer*/
{
	int i, j, k;
	for (i = 0; i < 4 * I; i++)
	{
		for (j = 0; j < 4 * J; j++)
		{
			for (k = 0; k < 4 * K; k++)
			{
				mono_snap[i][j][k] = 0;
			}
		}
	}
	for (int ijk = 0; ijk < I * J * K * 16; ijk++)
	{
		i = seed_i[ijk][0];
		j = seed_j[ijk][0];
		k = seed_k[ijk][0];
		int ip = i + 1, im = i - 1, jp = j + 1, jm = j - 1, kp = k + 1, km = k - 1;
		if (ip == 4 * I)
		{
			ip = 0;
		}
		if (im == -1)
		{
			im = 4 * I - 1;
		}
		if (jp == 4 * J)
		{
			jp = 0;
		}
		if (jm == -1)
		{
			jm = 4 * J - 1;
		}
		if (kp == 4 * K)
		{
			kp = 0;
		}
		if (km == -1)
		{
			km = 4 * K - 1;
		}
		int sumI = 0;
		int sumII = 0;
		if (k % 2 == 0 && type[i][j][k] == 0 && site[i][j][k] == 1)
		{
			sumI = s_cur[i][j][k] + s_cur[ip][jp][k] + s_cur[ip][j][kp] + s_cur[i][jp][kp];
			sumII = s_cur[i][j][k] + s_cur[im][jm][k] + s_cur[im][j][km] + s_cur[i][jm][km];
			if (sumI > 0)
			{
				mono_snap[i][j][k]++;
			}
			else if (sumI < 0)
			{
				mono_snap[i][j][k]--;
			}
			else {}

			if (sumII > 0)
			{
				mono_snap[im][jm][km]--;
			}
			else if (sumII < 0)
			{
				mono_snap[im][jm][km]++;
			}
			else {}
		}
	}
	std::ofstream outfile;
	outfile.open("Mono_snap.txt", std::ios_base::app);
	for (k = 0; k < 4 * K; k++)
	{
		outfile << "Layer=" << k << endl;
		for (i = 0; i < 4 * I; i++)
		{
			for (j = 0; j < 4 * J; j++)
			{
				cout << mono_snap[i][j][k] << "\t";
				if (mono_snap[i][j][k] == 0)
				{
					outfile << "no\t";
				}
				else
				{
					outfile << 0 << "\t";
				}
				//outfile << mono_snap[i][j][k]<<"\t";
			}
			cout << endl;
			outfile << endl;
		}
		cout << endl;
		cout << endl;
		cout << endl;
		outfile << endl;
		outfile << endl;
	}
}

/* Input parameter : The latest flipped spin / Output : Type 0 Dy of the next tetrahedron */
void tetra_coordinate(int* i, int* j, int* k, int spin_num, int tetratype)
{
	int ii = i[spin_num];
	int jj = j[spin_num];
	int kk = k[spin_num];
	int ip = ii + 1;
	int im = ii - 1;
	int jp = jj + 1;
	int jm = jj - 1;
	int kp = kk + 1;
	int km = kk - 1;
	int dy_type = type[ii][jj][kk];
	if (ip == 4 * I)
	{
		ip = 0;
	}
	if (im == -1)
	{
		im = 4 * I - 1;
	}
	if (jp == 4 * J)
	{
		jp = 0;
	}
	if (jm == -1)
	{
		jm = 4 * J - 1;
	}
	if (kp == 4 * K)
	{
		kp = 0;
	}
	if (km == -1)
	{
		km = 4 * K - 1;
	}

	switch (tetratype) {
	case 1:
		switch (dy_type)
		{
		case 0:
			i[0] = ii;
			j[0] = jj;
			k[0] = kk;
			break;
		case 1:
			i[0] = ii;
			j[0] = jm;
			k[0] = km;
			break;
		case 2:
			i[0] = im;
			j[0] = jj;
			k[0] = km;
			break;
		case 3:
			i[0] = im;
			j[0] = jm;
			k[0] = kk;
			break;
		}
		//check#4
		break;
	case -1:
		switch (dy_type)
		{
		case 0:
			i[0] = ii;
			j[0] = jj;
			k[0] = kk;
			break;
		case 1:
			i[0] = ii;
			j[0] = jp;
			k[0] = kp;
			break;
		case 2:
			i[0] = ip;
			j[0] = jj;
			k[0] = kp;
			break;
		case 3:
			i[0] = ip;
			j[0] = jp;
			k[0] = kk;
			break;
		}
		break;
	}
}

void tetra_rearrange(int* i, int* j, int* k, int tetratype)
{
	int ii = i[0];
	int jj = j[0];
	int kk = k[0];
	int ip = ii + 1;
	int im = ii - 1;
	int jp = jj + 1;
	int jm = jj - 1;
	int kp = kk + 1;
	int km = kk - 1;

	if (ip == 4 * I)
	{
		ip = 0;
	}
	if (im == -1)
	{
		im = 4 * I - 1;
	}
	if (jp == 4 * J)
	{
		jp = 0;
	}
	if (jm == -1)
	{
		jm = 4 * J - 1;
	}
	if (kp == 4 * K)
	{
		kp = 0;
	}
	if (km == -1)
	{
		km = 4 * K - 1;
	}
	if (tetratype == 1)
	{
		i[1] = i[0];
		j[1] = jp;
		k[1] = kp;
		i[2] = ip;
		j[2] = j[0];
		k[2] = kp;
		i[3] = ip;
		j[3] = jp;
		k[3] = k[0];
	}
	else
	{
		i[1] = i[0];
		j[1] = jm;
		k[1] = km;
		i[2] = im;
		j[2] = j[0];
		k[2] = km;
		i[3] = im;
		j[3] = jm;
		k[3] = k[0];
	}
}

void tetra_info_update(int* i, int* j, int* k, int loop_step, int tetratype)
{
	loop_tetra_i[loop_step] = i[0];
	loop_tetra_j[loop_step] = j[0];
	loop_tetra_k[loop_step] = k[0];
	loop_tetra_type[loop_step] = tetratype;
	tetra[i[0]][j[0]][k[0]][(tetratype + 1) / 2]++;
}

void spin_info_update(int* i, int* j, int* k, int flip_num, int loop_step)
{
	int iflip = i[flip_num];
	int jflip = j[flip_num];
	int kflip = k[flip_num];
	loop_i[loop_step] = iflip;
	loop_j[loop_step] = jflip;
	loop_k[loop_step] = kflip;
	s_cur[iflip][jflip][kflip] *= -1;
}

// Stupid C++ won't allow multidimensional array as an input parameter. What a stupidity
void copy_spin()
{
	int i = 0;
	int j = 0;
	int k = 0;
	for (i = 0; i < 4 * I; i++)
	{
		for (j = 0; j < 4 * J; j++)
		{
			for (k = 0; k < 4 * K; k++)
			{
				s_init[i][j][k] = s_cur[i][j][k];
			}
		}
	}
}

void copy_spin_2()
{
	int i = 0;
	int j = 0;
	int k = 0;
	for (i = 0; i < 4 * I; i++)
	{
		for (j = 0; j < 4 * J; j++)
		{
			for (k = 0; k < 4 * K; k++)
			{
				s_cur[i][j][k] = s_init[i][j][k];
			}
		}
	}
}

int inner_product()
{
	int i = 0;
	int j = 0;
	int k = 0;
	int num = 0;

	for (i = 0; i < 4 * I; i++)
	{
		for (j = 0; j < 4 * J; j++)
		{
			for (k = 0; k < 4 * K; k++)
			{
				num = num + s_cur[i][j][k] * s_init[i][j][k];
			}
		}
	}
	return num;
}

double min3(double a, double b, double c)
{
	double r;
	r = a < b ? a : b;
	r = r < c ? r : c;
	return r;
}

double min4(double a, double b, double c, double d)
{
	double r;
	r = a < b ? a : b;
	r = r < c ? r : c;
	r = r < d ? r : d;
	return r;
}

double myrand(unsigned int& iseed)
{
	const static unsigned int a = 1372383749ul, c = 1289706101ul;
	const static double m = 4294967296.0;

	iseed = a * iseed + c;
	return(((double)iseed) / m);
}

int random_int(unsigned int& iseed, double(*ran_generator) (unsigned int&), int range_low, int range_high)
{
	return (int)(ran_generator(iseed) * (range_high + 1));
}

inline int random_int_myrand(double rand, int high)
{
	return (int)(rand * (high + 1));
}

void read_spin()
{
	ifstream infile("spin.txt");

	if (infile.fail()) {
		cerr << "Can't open the spin file" << endl;
		exit(1);
	}

	double temperature;
	int i, j, k, spin;

	infile >> temperature;
	T = temperature / T_step; // Temperature

	cout << temperature << endl;
	while (infile >> i >> j >> k >> spin)
	{
		cout << i << j << k << spin << endl;
	}
}