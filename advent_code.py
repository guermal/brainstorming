import sys
sys.path.append('/Users/Mohammed/Desktop/techinterview/')

import numpy as np


def get_adjacent_coordinates(matrice,i,j):
    l,w = np.shape(matrice)
    adjacents = [(i,j+1),(i,j-1),(i+1,j),(i-1,j),(i+1,j+1),(i+1,j-1),(i-1,j+1),(i-1,j-1)]
    adjacents = [adjacent for adjacent in adjacents if adjacent[0] >= 0 and adjacent[0] < l and adjacent[1] >= 0 and adjacent[1] < w]
    '''for adjacent in adjacents:
        if matrice[adjacent[0]][adjacent[1]].isdigit()==False and matrice[adjacent[0]][adjacent[1]] != '.':
            return True'''
    return adjacents

with open('info5.txt','r') as file:
    matrice = []
    lines = file.readlines()
    total = 0
    for line in lines:
        line = line.strip()
        line = list(line)
        matrice.append(np.array(line))
    print(np.shape(matrice),'matrice')
    for i in range(np.shape(matrice)[0]):
        j = 0
        while j < np.shape(matrice)[1]:
            coordinates = []
            
            if matrice[i][j]== '*':
                output = get_adjacent_coordinates(matrice,i,j)
                output = [coordinate for coordinate in output if matrice[coordinate[0]][coordinate[1]].isdigit()]
                #sort with respect to the columns lowest value to highest value
                output = sorted(output, key=lambda x: x[1])
                '''output = sorted(output, key=lambda x: x[1])
                print(output,'output')
                exit()'''
                #output = sorted(output, key=lambda x: x[1], reverse=True)
                if i == 137 and j==110:
                    print(output,'output')
                    print(len(output),'len(output)')
                    
                    if len(output) < 2:
                        print(output,'output2')

                
                if len(output) >= 2:
                    vec = []
                    seen = []
                    for coordinate in output:
                        
                        if (coordinate[0],coordinate[1]) not in seen:
                            dig = matrice[coordinate[0]][coordinate[1]]
                            seen.append((coordinate[0],coordinate[1]))
                            k = max(0,coordinate[1]-1)
                            while k >= 0:
                                
                                if matrice[coordinate[0]][k].isdigit():
                                    if (coordinate[0],k) not in seen:
                                    
                                        dig = matrice[coordinate[0]][k] + dig
                                        seen.append((coordinate[0],k))
                                        k = k - 1
                                        
                                else:
                                    
                                    break

                            k = min(np.shape(matrice)[1]-1,coordinate[1]+1)
                            while k < np.shape(matrice)[1]:
                                if matrice[coordinate[0]][k].isdigit():
                                    if (coordinate[0],k) not in seen:
                                        dig =  dig + matrice[coordinate[0]][k]
                                        seen.append((coordinate[0],k))
                                        k = k + 1
                                        
                                else:
                                    
                                    break
                                    
                                
                            #print(dig,'dig after both sides')
                            vec.append(int(dig))
                    
                    '''if i == 137 and j==110:
                        print(vec,'vec')
                        exit()
                    print(vec,'vec2')'''
                    if len(vec) >= 2:
                        print(vec,'vec')
                        total += np.prod(vec)
                        

            j = j + 1
                
print(total,'total')
exit()












with open('info4.txt','r') as file:
    matrice = []
    lines = file.readlines()
    total = 0
    for line in lines:
        line = line.strip()
        line = list(line)
        matrice.append(np.array(line))
    print(np.shape(matrice),'matrice')
    for i in range(np.shape(matrice)[0]):
        j = 0
        while j < np.shape(matrice)[1]:
            coordinates = []
            
            if matrice[i][j].isdigit():
                dig = matrice[i][j]
                counter = 0
                coordinates.append((i,j))
                k = j + 1
                if k < np.shape(matrice)[1]:
                    while k < np.shape(matrice)[1]:
                        if matrice[i][k].isdigit():
                            coordinates.append((i,k))
                            dig = dig + matrice[i][k]
                            k = k + 1
                        else:

                            break
                for coordinate in coordinates:
                    output = get_adjacent_coordinates(matrice,coordinate[0],coordinate[1])
                    if output == True:
                        total += int(dig)
                        print(dig,'dig')
                        
                        break
                j = k
            else:
                j = j + 1
                
print(total,'total')
exit()

                    











dict = {'red':12,'green':13,'blue':14}
with open('info3.txt','r') as file:
    lines = file.readlines()
    total = 0
    for line in lines:
        internal_dict = {'red':0,'green':0,'blue':0}
        line = line.strip()
        print(line,'line')
        line = line.split(':')
        id = line[0].split(' ')[1]
        print(id,'id')
        picks = line[1].split(';')
        #picks = picks[0].split(',')
        counter = 0
        print(picks,'picks')
        for pick in picks:
            print(pick,'pick')
            pick = pick.split(',')
            for pik in pick:
                print(pik,'pik')
                pik = pik.split(' ')
                color = pik[2]
                count = pik[1]
                print(color,'color')
                print(count,'count')
                if int(count) > internal_dict[color]:
                    internal_dict[color] = int(count)
        print(internal_dict,'internal_dict')
        total_internal = 1
        for key, value in internal_dict.items():
            total_internal *= value
        total += total_internal
            
        
        
print(total,'total')
exit()









with open('info2.txt','r') as file:
    lines = file.readlines()
    total = 0
    tab = ['one','two','three','four','five','six','seven','eight','nine','ten']
    for line in lines:
        string = ''
        line = line.strip()
        i = 0
        while i < len(line):
            if line[i].isdigit():
                string = string + line[i]
                i+=1
            else:

                char = line[i]
                
                
                j = i+1
                if j >= len(line):
                    i = i+1
                    break
                else:

                    while j < len(line):
                        if line[j].isdigit() == False:
                            char = char + line[j]
                            #print(char,'char')
                            
                            
                            if char in tab:
                                nm = tab.index(char) + 1
                                string = string + str(nm)
                                i=i+1
                                break
                            else:
                                
                                j+=1
                                if j >= len(line):
                                    i = i+1
                                    break

                        else:
                            #string = string + line[j]
                            i=i+1
                            break
        
        
        

                
            
                            
                    
                    
                
        #now access first and last digit , concat them and add to total
        if len(string) > 1:
            print(string,'befre')
            string = string[0] + string[-1]
        else:
            string = string + string
        
        print(string,'here')
        total += int(string)

print(total)
exit()












with open('info.txt', 'r') as file:
    lines = file.readlines()
current_direction = 50
counter = 0
for line in lines:
    line = line.strip()
    sign = line[0]
    rot = int(line[1:])
    if sign == 'L':
        rot = -rot
    else:
        rot = rot
    current_direction2 = current_direction
    if rot > 0:
        for i in range(1,rot+1):
            current_direction2 = (current_direction2 + 1)
            if current_direction2 == 100:
                
                counter += 1
           
                current_direction2 = 0
            
    else:

        for i in range(1,abs(rot)+1):
            current_direction2 = (current_direction2 - 1)
            if current_direction2 == -1:
                counter += 1
            
                current_direction2 = 99
            
    
        
    print(counter,'here')
    
    current_direction = (current_direction + rot) % 100

    '''if current_direction == 0:
        counter += 1'''

print(counter)
