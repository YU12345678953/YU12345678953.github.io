package main;

import java.io.File;
import java.io.FileNotFoundException;
import java.util.*;

public class DatabaseProcessing {
   private static MyBST<String,PeopleRecord> bst = new MyBST<>();
   private MyHeap<PeopleRecord> heap = new MyHeap<>();
    
    public void loadData(String filename) {
    	try {
    		Scanner sc = new Scanner(new File(filename));
    		while(sc.hasNextLine()) {
    			String line = sc.nextLine();
    			PeopleRecord newrecord = new PeopleRecord(line);
    			String key = newrecord.getGivenName()+ " " + newrecord.getFamilyName();
    			bst.insert(key,newrecord); //loads all records into an instance of the class MyBST
    		}
    		sc.close();
    	}catch(FileNotFoundException e) {
    		System.out.println("file not found " + filename);
            e.printStackTrace();
    	}
    }
    public ArrayList<PeopleRecord> search(String givenName, String familyName) {
    	return bst.search(givenName+" "+familyName);
    }
    private static final Comparator<PeopleRecord> BIRTHDAY_COMPARATOR = (p1, p2) ->convertFormat(p1.getBirthday()).compareTo(convertFormat(p2.getBirthday()));

    // Comparator sorted by name
    public static String convertFormat(String birthday) {
    	String[] parts = birthday.split("/");
    	return parts[2]+parts[0]+parts[1];
    }
    private static final Comparator<PeopleRecord> NAME_COMPARATOR = (p1, p2) -> {
        int result = p1.getGivenName().compareTo(p2.getGivenName());
        if (result == 0) {
            return p1.getFamilyName().compareTo(p2.getFamilyName());
        }
        return result;
    };

    // sort by birthday
    public ArrayList<PeopleRecord> sortByBirthday() {
        return sortRecords(BIRTHDAY_COMPARATOR);
    }

    // sort by name
    public ArrayList<PeopleRecord> sortByName() {
        return sortRecords(NAME_COMPARATOR);
    }

    // sorting method passed into the Comparator
    private ArrayList<PeopleRecord> sortRecords(Comparator<PeopleRecord> comparator) {
        for (PeopleRecord record : bst.getAllRecords()) {
            MyHeap.Node<PeopleRecord> node = new MyHeap.Node<>(record);
            heap.push(node);
        }

        ArrayList<PeopleRecord> sortedRecords = new ArrayList<>();
        int size = heap.allNodes().size();
        for (int i = 0; i < size; i++) {
            sortedRecords.add(heap.pop().getData());
        }

        // Sort according to the Comparator.
        sortedRecords.sort(comparator);
        return sortedRecords;
    }
    
    
    	 
    public void getMostFrequentWords(int count, int len) throws ShortLengthException {
    	if(len < 3) {
    		throw new ShortLengthException("length should be at least 3");
    	}
    	MyHashmap<String,Integer> wordFreqMap = new MyHashmap<>();
    	ArrayList<PeopleRecord> records = bst.getAllRecords();
    	for(PeopleRecord pr : records) {
    		addHashmap(pr.getGivenName(),wordFreqMap,len);
    		addHashmap(pr.getFamilyName(),wordFreqMap,len);
    		addHashmap(pr.getCompanyName(),wordFreqMap,len);
    		addHashmap(pr.getAddress(),wordFreqMap,len);
    		addHashmap(pr.getCity(),wordFreqMap,len);
    		addHashmap(pr.getCounty(),wordFreqMap,len);
    		addHashmap(pr.getState(),wordFreqMap,len);
    	}
    	ArrayList<Element> al = new ArrayList<>();
        for (String word : wordFreqMap.keySet()) {
            al.add(new Element(word, wordFreqMap.get(word)));
        }

    	 al.sort((e1, e2) -> Integer.compare(e2.num, e1.num));

    	int i = 0;
    	while(count > 0 && i<al.size()) {
    		System.out.print(al.get(i).word+ ": " + al.get(i).num + " ");
    		i++;
    		count--;
    	}System.out.println();
    }
    static class Element implements Comparable<Element>{
    	int num;
    	String word;
    	public Element(String word,int num) {
    		this.num = num;
    		this.word = word;
    	}
    	
    	public int compareTo(Element that) {
            return Integer.compare(this.num, that.num);
        }
    }
    static ArrayList<Element> al = new ArrayList<>();
    public void addHashmap(String key,MyHashmap<String,Integer> hashmap,int len) {
    	String[] keys = key.split("[^a-zA-Z]+");// to ensure that the word here includes nothing but 26 alphabet
    	for(String word:keys) {
    	if(word.length() >= len) {
    		word = word.toLowerCase();
    		//if the word have not inserted in the hash map
    		if(hashmap.get(word) == null) {
    			hashmap.put(word,1);

    			}
    		//if the word already in the hash map
    		else {
    			int times = hashmap.get(word);
    			hashmap.put(word, times + 1);

    			}
    	}
    }
    }
    public static void main(String[] args) throws ShortLengthException {
    	DatabaseProcessing db = new DatabaseProcessing();
    	db.loadData("people.txt");
    	System.out.println("---------------------");
		System.out.println("test the search method");
        System.out.println(db.search("James", "Butt")); 
        
        System.out.println("---------------------"); 
        System.out.println("This is sorted record list by name:");
        for (PeopleRecord record : db.sortByName()) {
            System.out.println(record.getGivenName() + " " + record.getFamilyName());
        }

        // sort by birthday
        System.out.println("---------------------");
        System.out.println("This is sorted record list by birthday:");
        for (PeopleRecord record : db.sortByBirthday()) {
            System.out.println(record.getBirthday() + " - " + record.getGivenName() + " " + record.getFamilyName());
        }
 
        System.out.println("---------------------");
		System.out.println("The most frequent words are:");
        db.getMostFrequentWords(10, 3);
        System.out.println("---------------------");
        bst.printBST(bst.root,"",3);      
    }
}

class ShortLengthException extends Exception{
	public ShortLengthException(String str) {
	super(str);}
} 

class PeopleRecord implements Comparable<PeopleRecord>{
	private String givenName;
    private String familyName;
    private String companyName;
    private String address;
    private String city;
    private String county;
    private String state;
    private String zip;
    private String phone1;
    private String phone2;
    private String email;
    private String web;
    private String birthday;
    
    public PeopleRecord(String dataLine) {
        String[] fields = dataLine.split(";");
        this.givenName = fields[0];
        this.familyName = fields[1];
        this.companyName = fields[2];
        this.address = fields[3];
        this.city = fields[4];
        this.county = fields[5];
        this.state = fields[6];
        this.zip = fields[7];
        this.phone1 = fields[8];
        this.phone2 = fields[9];
        this.email = fields[10];
        this.web = fields[11];
        this.birthday = fields[12];
    }
    public String getGivenName() {
        return givenName;
    }

    public String getFamilyName() {
        return familyName;
    }
    public String getCompanyName() {
        return companyName;
    }
    public String getAddress() {
        return address;
    }
    public String getCity() {
        return city;
    }
    public String getCounty() {
        return county;
    }
    public String getState() {
        return state;
    }
    public String getBirthday() {
    	return birthday;
    }
    public String toString() {
    	return "Name: " + givenName + " " + familyName + ", Company: " + companyName +
                ", Address: " + address + ", City: " + city + ", State: " + state + 
                ", Phone1: " + phone1 + ", Email: " + email;
    }
    public int compareTo(PeopleRecord other) {
        int result = this.givenName.compareTo(other.givenName);
        if (result == 0) {
            return this.familyName.compareTo(other.familyName);
        }
        return result;
    }
}

class MyBST<K extends Comparable<K>, V> {
    BSTNode<K, V> root;
    int height = -1;//initialize the height

    
    static class BSTNode<K, V> {
        K key;
        ArrayList<V> values;
        BSTNode<K, V> left;
        BSTNode<K, V> right;

        public BSTNode(K key, V value) {
            this.key = key;
            this.values = new ArrayList<>();
            this.values.add(value);
            this.left = null;
            this.right = null;
        }
    }

  
    public void insert(K key, V newrecord) {
        BSTNode<K, V> node = root;
        BSTNode<K, V> parent = null;
        //if the tree is empty
        if (node == null) {
            root = new BSTNode<>(key, newrecord);
            return;
        }

        while (node != null) {
            parent = node;
            int result = key.compareTo(node.key);
            if (result < 0) {
                node = node.left;
            } else if (result > 0) {
                node = node.right;
            } else {
                node.values.add(newrecord);// if we find the node that the key equals to the key we enter
                return;
            }
        }
        //if we do not find the key that we enter
        if (key.compareTo(parent.key) < 0) {
            parent.left = new BSTNode<>(key, newrecord);
        } else {
            parent.right = new BSTNode<>(key, newrecord);
        }
    }

 
    public ArrayList<V> search(K key) {
        BSTNode<K, V> node = root;
        while (node != null) {
            int result = key.compareTo(node.key);
            if (result < 0) {
                node = node.left;
            } else if (result > 0) {
                node = node.right;
            } else {
                return node.values;
            }
        }
        return null;// do not find the key
    }

   
    public int[] getInfo() {
        int[] info = new int[2];
        Stack<BSTNode<K, V>> s = new Stack<>();
        ArrayList<BSTNode<K, V>> explored = new ArrayList<>();
        
        if (root == null) {
            info[0] = 0; //number of node
            info[1] = 0; //height
            return info;
        }

        s.push(root);
        //use a stack to add all node into the arraylist explored, in this way we can calculate the number
        while (!s.isEmpty()) {
            BSTNode<K, V> current = s.pop();
            if (current.right != null) s.push(current.right);
            if (current.left != null) s.push(current.left);
            explored.add(current);
        }
        
        info[0] = explored.size(); // number of nodes
        info[1] = calculateHeight(root); // height
        return info;
    }
    //using recursion to calculate the height
    public int calculateHeight(BSTNode<K, V> node) {
        if (node == null) {
            return -1;
        }
        int leftHeight = calculateHeight(node.left);
        int rightHeight = calculateHeight(node.right);
        return Math.max(leftHeight, rightHeight) + 1; 
    }

    public ArrayList<V> getAllRecords() {
        ArrayList<V> records = new ArrayList<>();
        inOrder(root, records);
        return records;
    }


    private void inOrder(BSTNode<K, V> node, ArrayList<V> records) {
        if (node == null) return;
        inOrder(node.left, records);
        records.addAll(node.values);
        inOrder(node.right, records);
    }
    public void printBST(BSTNode<K,V> node, String prefix, int depth) {
        if (node != null && depth > 0) {
            System.out.println(prefix + "- " + node.key);
            printBST(node.left, prefix + "  | ", depth - 1);
            printBST(node.right, prefix + "  ", depth - 1);
        }
    }
}

class MyHeap<T extends Comparable<T>> {
    private List<Node<T>> nodes = new ArrayList<>(); 
    
    // Static inner class representing a node in the heap
    static class Node<T extends Comparable<T>> {
        private T data;

        public Node(T data) {
            this.data = data;
        }

        public T getData() {
            return data;
        }
    }
    
    //insert a new node
    public void push(Node<T> newNode) {
        nodes.add(newNode); 
        int currentIndex = nodes.size() - 1;
        shiftUp(currentIndex);
    }
    
    // Remove and return the smallest node
    public Node<T> pop() {
        if (nodes.isEmpty()) {
            return null; 
        }

        Node<T> rootNode = nodes.get(0);
        Node<T> lastNode = nodes.remove(nodes.size() - 1);

        if (!nodes.isEmpty()) {
            nodes.set(0, lastNode);
            shiftDown(0);
        }
        return rootNode;
    }


    // Shift the node up
    private void shiftUp(int index) {
        while (index > 0) {
            int parentIndex = (index - 1) / 2;
            if (nodes.get(index).getData().compareTo(nodes.get(parentIndex).getData()) < 0) {
                swap(index, parentIndex);
                index = parentIndex;
            } else {
                break;
            }
        }
    }

    // Shift the node down
    private void shiftDown(int index) {
        int size = nodes.size();
        while (index < size) {
            int leftChild = 2 * index + 1;
            int rightChild = 2 * index + 2;
            int smallest = index;

            if (leftChild < size && nodes.get(leftChild).getData().compareTo(nodes.get(smallest).getData()) < 0) {
                smallest = leftChild;
            }
            if (rightChild < size && nodes.get(rightChild).getData().compareTo(nodes.get(smallest).getData()) < 0) {
                smallest = rightChild;
            }

            if (smallest != index) {
                swap(index, smallest); 
                index = smallest; 
            } else {
                break;
            }
        }
    }

    //Swap two nodes in the list
    private void swap(int i, int j) {
        Node<T> temp = nodes.get(i);
        nodes.set(i, nodes.get(j));
        nodes.set(j, temp);
    }
    
    //Get all nodes
    public List<Node<T>> allNodes() {
        return nodes;
    }
}

class MyHashmap<K,V> {
	static class Entry<K,V>{
		K key;
		V value;
		
		public Entry(K key, V value) {
			this.key =key;
			this.value = value;
		}
	}
	private int capacity = 16;// initial capacity
	private int size;// record the number of element
	private Entry<K, V>[] table;
	private final double loadfactor = 0.75;
	private  final Entry<K, V> DELETED = new Entry<>(null, null);
		
	public MyHashmap() {
        table = new Entry[capacity];
    }
	//calculate the hash value
	public int hash(K key) {
		return Math.abs(key.hashCode());
	}
	public void put(K key, V value) {
		if ( size/capacity > loadfactor) resize();
		int index = hash(key)% capacity;
		int i = 1;
		while (table[index]!=null) {
			if(table[index].key.equals(key)) {
				table[index].value = value;
				return;
			}
			index = (index + i*i)%capacity;//quadratic probing
			i++;
		}
		//insert new entry
		table[index] = new Entry<>(key,value);
		size++;
	}
	public void resize() {
	    capacity = capacity * 2;
	    Entry<K, V>[] newtable = new Entry[capacity];
	    for (Entry<K, V> en : table) {
	        if (en != null && en != DELETED) {  // 忽略已删除的标记
	        	// calculate new index
	            int index = hash(en.key) % capacity;
	            int i = 1;
	            while (newtable[index] != null) {
	                index = (index + i * i) % capacity;
	                i++;
	            }
	            newtable[index] = new Entry<>(en.key, en.value);
	        }
	    }
	    table = newtable;
	}
	
	//implement search
	public V get(K key){
		int index = hash(key) % capacity;
		for(int i =1;i<capacity;i++) {
			if(table[index]!= null) {
				if(table[index].key.equals(key)) return table[index].value;
			}
			index = (index + i*i) % capacity;
		}return null;
	}
	public V delete(K key) {
	    int index = hash(key) % capacity;
	    for (int i = 1; i < capacity; i++) {
	        if (table[index] != null) {
	            if (table[index].key.equals(key)) {
	                V deleted = table[index].value;
	                table[index] = DELETED;  
	                size--;
	                return deleted;
	            }
	        }
	        index = (index + i * i) % capacity;
	    }
	    return null;
	}
    //retrieve all keys in the hash map
	public Iterable<K> keySet() {
        ArrayList<K> keys = new ArrayList<>();
        for (Entry<K, V> entry : table) {
            if (entry != null) {
                keys.add(entry.key);
            }
        }
        return keys;
    }
	
}